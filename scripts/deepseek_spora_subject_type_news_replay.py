"""Continue an isolated type head using weakly labeled news and synthetic replay."""
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import pyarrow.parquet as parquet
import torch
from torch import nn
from torch.nn import functional as F

from scripts import deepseek_spora_runtime_chat as runtime
from scripts.deepseek_cluener_locator_train import TRAIN, TRAIN_SHA
from scripts.deepseek_cluener_span_audit import SOURCE as VALIDATION, SOURCE_SHA
from scripts.deepseek_spora_interleaved_natural_transaction import HEADS, SOURCE as CHECKPOINT, source_paths
from scripts.deepseek_spora_subject_type_cluener_audit import OUT as AUDIT, select
from scripts.deepseek_spora_subject_type_probe import OUT as PARENT, features, make_rows

OUT = ROOT / 'runs/deepseek-spora-subject-type-news-replay-20261116'
COUNTS = {'name': 40, 'company': 20, 'organization': 20}


def select_train(training, validation):
    excluded_texts = {row['text'] for row in validation if isinstance(row.get('text'), str)}
    excluded_entities = {entity['entity'] for row in validation for entity in (row.get('entities') or [])
                         if entity.get('start_offset') == 0 and isinstance(entity.get('entity'), str)}
    eligible = []
    for row in training:
        text = row.get('text')
        if text in excluded_texts:
            continue
        leading = [entity for entity in (row.get('entities') or []) if entity.get('start_offset') == 0]
        if any(entity.get('entity') in excluded_entities for entity in leading):
            continue
        eligible.append(row)
    return select(eligible, COUNTS)


def summarize(rows, probabilities):
    items = []
    for row, score in zip(rows, probabilities):
        label = row['label'] if isinstance(row['label'], int) else int(row['label'] == 'name')
        items.append({'text_sha256': hashlib.sha256(row['text'].encode('utf-8')).hexdigest(),
                      'label': label, 'person_probability': score, 'predicted_person': score >= .5})
    return {'person_cases': sum(item['label'] == 1 for item in items),
            'person_correct': sum(item['label'] == 1 and item['predicted_person'] for item in items),
            'nonperson_cases': sum(item['label'] == 0 for item in items),
            'nonperson_correct': sum(item['label'] == 0 and not item['predicted_person'] for item in items),
            'rows': items}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.manual_seed(31709)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {**source_paths(), 'train_data': TRAIN, 'validation': VALIDATION, 'audit': AUDIT,
             'parent': PARENT / 'head.pt', 'parent_report': PARENT / 'result.json'}
    hashes = {name: runtime.sha(path) for name, path in paths.items()}
    prior_audit = json.loads(paths['audit'].read_text(encoding='utf-8'))
    parent_report = json.loads(paths['parent_report'].read_text(encoding='utf-8'))
    saved = torch.load(paths['parent'], map_location='cpu', weights_only=True)
    if (hashes['base'] != runtime.WEIGHT_SHA or hashes['train_data'] != TRAIN_SHA
            or hashes['validation'] != SOURCE_SHA or hashes['parent'] != parent_report['head_sha256']
            or prior_audit['source_sha256']['probe'] != hashes['parent']
            or any(saved['source_sha256'][name] != hashes[name] for name in source_paths())):
        raise ValueError('Source provenance mismatch')
    validation = parquet.read_table(VALIDATION).to_pylist()
    training = parquet.read_table(TRAIN).to_pylist()
    news_train = select_train(training, validation)
    news_eval = select(validation)
    if [row['text_sha256'] for row in news_eval] != [row['text_sha256'] for row in prior_audit['rows']]:
        raise ValueError('Audit selection changed')
    synthetic = make_rows()
    datasets = {'news_train': news_train, 'synthetic_train': synthetic['train'],
                'news_eval': news_eval, 'synthetic_eval': synthetic['eval'], 'stress': synthetic['stress']}
    runtime.CHECKPOINT = CHECKPOINT
    with tempfile.TemporaryDirectory(prefix='spora-subject-news-') as directory:
        runtime.WORKING_CHECKPOINT = Path(directory) / 'not-created.pt'
        chat = runtime.load_chat(natural_write_heads_path=HEADS)
        vectors = {}
        for name, rows in datasets.items():
            vectors[name] = features(chat, rows)
            print(json.dumps({'part': name, 'rows': len(rows)}), flush=True)
        if runtime.WORKING_CHECKPOINT.exists():
            raise ValueError('Unexpected working individual')
    width = saved['state']['weight'].shape[1]
    parent = nn.Linear(width, 1).eval()
    parent.load_state_dict(saved['state'], strict=True)
    candidate = nn.Linear(width, 1)
    candidate.load_state_dict(saved['state'], strict=True)
    news_y = torch.tensor([int(row['label'] == 'name') for row in news_train], dtype=torch.float32)
    synth_y = torch.tensor([row['label'] for row in synthetic['train']], dtype=torch.float32)
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=.00005, weight_decay=.01)
    for _ in range(300):
        loss = (F.binary_cross_entropy_with_logits(candidate(vectors['news_train']).squeeze(-1), news_y)
                + F.binary_cross_entropy_with_logits(candidate(vectors['synthetic_train']).squeeze(-1), synth_y)) / 2
        if not torch.isfinite(loss):
            raise ValueError('Non-finite loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    candidate.eval()
    results = {}
    with torch.inference_mode():
        for name in ('news_eval', 'synthetic_eval', 'stress'):
            results[name] = {}
            for label, head in (('parent', parent), ('candidate', candidate)):
                probs = head(vectors[name]).sigmoid().flatten().tolist()
                results[name][label] = summarize(datasets[name], probs)
    if any(runtime.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected input changed')
    OUT.mkdir()
    torch.save({'state': candidate.state_dict(), 'parent_sha256': hashes['parent'],
                'source_sha256': hashes}, OUT / 'head.pt')
    result = {'results': results, 'source_sha256': hashes, 'head_sha256': runtime.sha(OUT / 'head.pt'),
              'counts': {name: len(rows) for name, rows in datasets.items()},
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Leading entity type is a weak sentence-level proxy, not a verified grammatical subject.',
                              'Exact validation texts and leading entity names excluded from training; aliases and pretraining overlap remain possible.',
                              'The evaluation set and stress examples were already examined before this experiment.',
                              'No independent calibration, actual write, identity routing or real-world safety assessment.',
                              'Natural news source rights not independently verified; source text is not exported.']}
    (OUT / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                     encoding='utf-8')
    print(json.dumps({name: {label: {k: v for k, v in summary.items() if k != 'rows'}
                              for label, summary in heads.items()} for name, heads in results.items()}), flush=True)


if __name__ == '__main__':
    main()
