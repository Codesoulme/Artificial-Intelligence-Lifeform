"""Frozen-feature person/non-person probe; research only, no memory writes."""
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from torch import nn
from torch.nn import functional as F

from scripts import deepseek_spora_runtime_chat as runtime
from scripts.deepseek_spora_interleaved_natural_transaction import HEADS, SOURCE, source_paths
from scripts.deepseek_spora_natural_observation_transaction_pilot import route

OUT = ROOT / 'runs/deepseek-spora-subject-type-probe-20261116'
TRAIN_NAMES = ('阿禾', '小竹', '小秋', '阿榆', '周晓凡', '叶清和', '沈佳禾', '胡明宇')
EVAL_NAMES = ('阿泽', '小彤', '罗景川', '许清远')
PERSON_TRAIN = ('{n}喜欢喝茶。', '{n}偏爱的饮料是豆浆。')
OBJECT_TRAIN = ('{n}咖啡馆提供的饮料是茶。', '{n}号列车供应的饮品是豆浆。')
PERSON_EVAL = ('听说{n}最近喜欢喝果汁。', '{n}平常最爱喝咖啡。')
OBJECT_EVAL = ('{n}餐厅的招牌饮品是咖啡。', '{n}牌饮料的口味是果汁。')
STRESS = (('person', '小林偏爱的饮料是酸奶。'),
          ('object', '小林咖啡馆的招牌饮料是咖啡。'),
          ('object', '小林号列车提供的饮料是茶。'),
          ('object', '小林牌饮料的名字是酸奶。'),
          ('person', '小林林偏爱的饮料是咖啡。'),
          ('person', '阿宁偏爱的饮料是豆浆。'))


def make_rows():
    if set(TRAIN_NAMES) & set(EVAL_NAMES):
        raise ValueError('Training and evaluation names overlap')
    groups = {}
    for group, names, person, objects in (
        ('train', TRAIN_NAMES, PERSON_TRAIN, OBJECT_TRAIN),
        ('eval', EVAL_NAMES, PERSON_EVAL, OBJECT_EVAL),
    ):
        groups[group] = [{'text': template.format(n=name), 'label': label, 'name': name}
                         for name in names for label, templates in ((1, person), (0, objects))
                         for template in templates]
    groups['stress'] = [{'text': text, 'label': int(label == 'person'), 'name': None}
                        for label, text in STRESS]
    texts = [row['text'] for rows in groups.values() for row in rows]
    if len(texts) != len(set(texts)):
        raise ValueError('Duplicate text')
    return groups


def features(chat, rows):
    chunks = []
    for start in range(0, len(rows), 8):
        batch = [{'text': row['text'], 'start': 0, 'end': 0, 'positive': True}
                 for row in rows[start:start + 8]]
        vectors, masks, _, _ = route.feature_batch(chat.base, chat.tokenizer, batch)
        chunks.append(route.pool(vectors, masks).cpu())
        print(json.dumps({'prepared': min(start + 8, len(rows)), 'total': len(rows)}), flush=True)
    return torch.cat(chunks)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.manual_seed(92731)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = source_paths()
    hashes = {name: runtime.sha(path) for name, path in paths.items()}
    if hashes['base'] != runtime.WEIGHT_SHA:
        raise ValueError('Protected base mismatch')
    groups = make_rows()
    runtime.CHECKPOINT = SOURCE
    with tempfile.TemporaryDirectory(prefix='spora-subject-type-') as directory:
        runtime.WORKING_CHECKPOINT = Path(directory) / 'not-created.pt'
        chat = runtime.load_chat(natural_write_heads_path=HEADS)
        vectors = {group: features(chat, rows) for group, rows in groups.items()}
        if runtime.WORKING_CHECKPOINT.exists():
            raise ValueError('Unexpected working individual')
    y = torch.tensor([row['label'] for row in groups['train']], dtype=torch.float32)
    head = nn.Linear(vectors['train'].shape[-1], 1)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0001, weight_decay=.01)
    for _ in range(300):
        loss = F.binary_cross_entropy_with_logits(head(vectors['train']).squeeze(-1), y)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    results = {}
    with torch.inference_mode():
        for group, rows in groups.items():
            probabilities = head(vectors[group]).sigmoid().flatten().tolist()
            output = [{**row, 'person_probability': probability,
                       'predicted_person': probability >= .5} for row, probability in zip(rows, probabilities)]
            results[group] = {'rows': output,
                              'person_cases': sum(row['label'] == 1 for row in output),
                              'person_correct': sum(row['label'] == 1 and row['predicted_person'] for row in output),
                              'object_cases': sum(row['label'] == 0 for row in output),
                              'object_correct': sum(row['label'] == 0 and not row['predicted_person'] for row in output)}
    if any(runtime.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected source changed')
    OUT.mkdir()
    torch.save({'state': head.state_dict(), 'source_sha256': hashes}, OUT / 'head.pt')
    result = {'results': results, 'source_sha256': hashes, 'head_sha256': runtime.sha(OUT / 'head.pt'),
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Small authored synthetic dataset; templates and entity types are limited.',
                              'Stress cases were previously examined and used to motivate this experiment.',
                              'A person classification does not establish registered identity, truth, or write intent.',
                              'No independent natural data, actual memory write, calibration or long-term behavior tested.',
                              'Feature extraction uses the existing full chat template and replaced model.']}
    (OUT / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                     encoding='utf-8')
    print(json.dumps({group: {key: val for key, val in data.items() if key != 'rows'}
                      for group, data in results.items()}), flush=True)


if __name__ == '__main__':
    main()
