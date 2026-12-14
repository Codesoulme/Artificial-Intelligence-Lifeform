"""Oracle-span subject type probe on frozen observation features."""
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
from scripts.audit_duie_subject_relations import SOURCE as DUIE, SOURCE_SHA as DUIE_SHA
from scripts.deepseek_cluener_locator_train import TRAIN, TRAIN_SHA
from scripts.deepseek_cluener_span_audit import SOURCE as CLUE, SOURCE_SHA as CLUE_SHA
from scripts.deepseek_spora_interleaved_natural_transaction import HEADS, SOURCE, source_paths
from scripts.deepseek_spora_natural_observation_transaction_pilot import route
from scripts.deepseek_spora_subject_type_cluener_audit import select as select_clue
from scripts.deepseek_spora_subject_type_duie_audit import select as select_duie
from scripts.deepseek_spora_subject_type_news_replay import OUT as NEWS, select_train

OUT = ROOT / 'runs/deepseek-spora-subject-span-type-probe-20261116'


def token_span(offsets, start, left, right, allowed):
    if not 0 <= left < right:
        raise ValueError('Invalid subject character span')
    mask = (offsets[:, 0] < start + right) & (offsets[:, 1] > start + left) & allowed
    indices = mask.nonzero(as_tuple=True)[0]
    if not len(indices):
        return mask, False
    return mask, bool(int(offsets[indices[0], 0]) == start + left
                      and int(offsets[indices[-1], 1]) == start + right)


def prepare_duie(source):
    selected = select_duie(source)
    result = []
    for row in selected:
        fact = source[row['source_index']]['spo_list'][0]
        subject = fact['subject']
        if hashlib.sha256(subject.encode('utf-8')).hexdigest() != row['subject_sha256']:
            raise ValueError('Subject digest mismatch')
        start = row['text'].index(subject)
        result.append({**row, 'left': start, 'right': start + len(subject)})
    return result


def extract(chat, rows):
    pooled, combined, representable = [], [], []
    for offset in range(0, len(rows), 8):
        batch = rows[offset:offset + 8]
        requests = [{'text': row['text'], 'start': 0, 'end': 0, 'positive': True} for row in batch]
        vectors, masks, offsets, starts = route.feature_batch(chat.base, chat.tokenizer, requests)
        spans = []
        for i, row in enumerate(batch):
            selected, exact = token_span(offsets[i], int(starts[i]), row['left'], row['right'], masks[i])
            spans.append(selected)
            representable.append(exact)
        sentence = route.pool(vectors, masks).cpu()
        subject = route.pool(vectors, torch.stack(spans)).cpu()
        pooled.append(sentence)
        combined.append(torch.cat([sentence, subject], dim=-1))
        print(json.dumps({'prepared': min(offset + 8, len(rows)), 'total': len(rows)}), flush=True)
    return torch.cat(pooled), torch.cat(combined), torch.tensor(representable, dtype=torch.bool)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.manual_seed(16121)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {**source_paths(), 'train_data': TRAIN, 'clue': CLUE, 'duie': DUIE,
             'baseline': NEWS / 'head.pt', 'baseline_report': NEWS / 'result.json'}
    hashes = {name: runtime.sha(path) for name, path in paths.items()}
    baseline_report = json.loads(paths['baseline_report'].read_text(encoding='utf-8'))
    saved = torch.load(paths['baseline'], map_location='cpu', weights_only=True)
    if (hashes['base'] != runtime.WEIGHT_SHA or hashes['train_data'] != TRAIN_SHA
            or hashes['clue'] != CLUE_SHA or hashes['duie'] != DUIE_SHA
            or hashes['baseline'] != baseline_report['head_sha256']
            or any(saved['source_sha256'][name] != hashes[name] for name in source_paths())):
        raise ValueError('Source provenance mismatch')
    clue = parquet.read_table(CLUE).to_pylist()
    duie_source = parquet.read_table(DUIE).to_pylist()
    duie = prepare_duie(duie_source)
    training = select_train(parquet.read_table(TRAIN).to_pylist(), clue)
    excluded_texts = {row['text'] for row in duie}
    excluded_subjects = {row['text'][row['left']:row['right']] for row in duie}
    training = [row for row in training if row['text'] not in excluded_texts
                and row['text'][:row['entity_length']] not in excluded_subjects]
    clue_eval = select_clue(clue)
    for row in training + clue_eval:
        row.update(left=0, right=row['entity_length'], label=int(row['label'] == 'name'))
    groups = {'train': training, 'clue': clue_eval, 'duie': duie}
    runtime.CHECKPOINT = SOURCE
    with tempfile.TemporaryDirectory(prefix='spora-subject-span-') as directory:
        runtime.WORKING_CHECKPOINT = Path(directory) / 'not-created.pt'
        chat = runtime.load_chat(natural_write_heads_path=HEADS)
        data = {}
        for name, rows in groups.items():
            data[name] = extract(chat, rows)
            print(json.dumps({'part': name, 'rows': len(rows), 'representable': int(data[name][2].sum())}), flush=True)
        if runtime.WORKING_CHECKPOINT.exists():
            raise ValueError('Unexpected working individual')
    sentence, combined, valid = data['train']
    labels = torch.tensor([row['label'] for row in training], dtype=torch.float32)
    if not bool(valid.any()) or len(labels[valid].unique()) != 2:
        raise ValueError('Both subject types must be present')
    head = nn.Linear(combined.shape[-1], 1)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.00005, weight_decay=.01)
    for _ in range(300):
        loss = F.binary_cross_entropy_with_logits(head(combined[valid]).squeeze(-1), labels[valid])
        if not torch.isfinite(loss):
            raise ValueError('Non-finite training loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    baseline = nn.Linear(sentence.shape[-1], 1).eval()
    baseline.load_state_dict(saved['state'], strict=True)
    head.eval()
    results = {}
    with torch.inference_mode():
        for name in ('clue', 'duie'):
            sentence, combined, valid = data[name]
            labels = torch.tensor([row['label'] for row in groups[name]], dtype=torch.bool)
            results[name] = {'total': len(labels), 'representable': int(valid.sum())}
            for model_name, logits in (('whole_sentence', baseline(sentence)), ('oracle_span', head(combined))):
                predicted = logits.flatten().sigmoid() >= .5
                results[name][model_name] = {
                    'person_cases': int((labels & valid).sum()),
                    'person_correct': int((predicted & labels & valid).sum()),
                    'nonperson_cases': int((~labels & valid).sum()),
                    'nonperson_correct': int((~predicted & ~labels & valid).sum())}
    if any(runtime.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected input changed')
    OUT.mkdir()
    torch.save({'state': head.state_dict(), 'source_sha256': hashes}, OUT / 'head.pt')
    result = {'results': results, 'train_total': len(training), 'train_representable': int(data['train'][2].sum()),
              'source_sha256': hashes, 'head_sha256': runtime.sha(OUT / 'head.pt'),
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Uses gold character span at evaluation; no autonomous subject locator or identity linking.',
                              'Training labels are leading news entity types, not verified grammatical subjects.',
                              'CLUENER and DuIE validation sets have been inspected; pretraining overlap unknown.',
                              'Only exact token-representable spans are scored; exclusions are reported.',
                              'No threshold calibration, natural write, persistence or history evaluation.',
                              'DuIE mirror license unspecified; DuIE is used for local inference only.']}
    (OUT / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                     encoding='utf-8')
    print(json.dumps(results, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
