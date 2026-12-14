"""Read-only comparison of predicted and annotated spans for subject typing."""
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
from scripts.deepseek_cluener_span_audit import SOURCE as CLUE, SOURCE_SHA as CLUE_SHA
from scripts.deepseek_spora_interleaved_natural_transaction import HEADS, SOURCE, source_paths
from scripts.deepseek_spora_natural_observation_transaction_pilot import route
from scripts.deepseek_spora_natural_write_span_diagnostic import selected_text
from scripts.deepseek_spora_subject_span_type_probe import OUT as TYPE, prepare_duie, token_span
from scripts.deepseek_spora_subject_type_cluener_audit import select as select_clue

OUT = ROOT / 'runs/deepseek-spora-predicted-subject-type-audit-20261116.json'


def summarize(rows):
    summary = {}
    for label, name in ((1, 'person'), (0, 'nonperson')):
        subset = [row for row in rows if row['label'] == label]
        summary[name] = {'cases': len(subset),
                         'gold_representable': sum(row['gold_representable'] for row in subset),
                         'predicted_span_available': sum(row['predicted_span_available'] for row in subset),
                         'predicted_span_exact': sum(row['predicted_span_exact'] for row in subset),
                         'predicted_type_correct': sum(row['predicted_type_correct'] for row in subset),
                         'predicted_span_and_type_correct': sum(row['predicted_span_and_type_correct'] for row in subset),
                         'oracle_type_correct_representable': sum(row['oracle_type_correct'] and row['gold_representable']
                                                                  for row in subset)}
    return summary


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {**source_paths(), 'clue': CLUE, 'duie': DUIE,
             'type': TYPE / 'head.pt', 'type_report': TYPE / 'result.json'}
    hashes = {name: runtime.sha(path) for name, path in paths.items()}
    type_report = json.loads(paths['type_report'].read_text(encoding='utf-8'))
    saved = torch.load(paths['type'], map_location='cpu', weights_only=True)
    if (hashes['base'] != runtime.WEIGHT_SHA or hashes['clue'] != CLUE_SHA or hashes['duie'] != DUIE_SHA
            or hashes['type'] != type_report['head_sha256']
            or any(saved['source_sha256'][name] != hashes[name] for name in source_paths())):
        raise ValueError('Source provenance mismatch')
    clue = select_clue(parquet.read_table(CLUE).to_pylist())
    for row in clue:
        row.update(left=0, right=row['entity_length'], label=int(row['label'] == 'name'))
    groups = {'clue': clue, 'duie': prepare_duie(parquet.read_table(DUIE).to_pylist())}
    locator_data = torch.load(route.LOCATOR / 'locator.pt', map_location='cpu', weights_only=True)
    locator = nn.Linear(locator_data['state']['weight'].shape[1], 1).eval()
    locator.load_state_dict(locator_data['state'], strict=True)
    head = nn.Linear(saved['state']['weight'].shape[1], 1).eval()
    head.load_state_dict(saved['state'], strict=True)
    runtime.CHECKPOINT = SOURCE
    results = {}
    with tempfile.TemporaryDirectory(prefix='spora-predicted-span-') as directory:
        runtime.WORKING_CHECKPOINT = Path(directory) / 'not-created.pt'
        chat = runtime.load_chat(natural_write_heads_path=HEADS)
        for group, cases in groups.items():
            rows = []
            for offset in range(0, len(cases), 8):
                batch = cases[offset:offset + 8]
                requests = [{'text': row['text'], 'start': 0, 'end': 0, 'positive': True} for row in batch]
                vectors, masks, offsets, starts = route.feature_batch(chat.base, chat.tokenizer, requests)
                token_vectors = torch.cat([F.layer_norm(vectors[:, i].float(), (vectors.shape[-1],))
                                           for i in range(2)], dim=-1)
                with torch.inference_mode():
                    scores = locator(token_vectors).squeeze(-1).sigmoid()
                predicted_masks, gold_masks, flags = [], [], []
                for i, row in enumerate(batch):
                    predicted, single = route.single_span_mask(scores[i], masks[i])
                    actual = selected_text(row['text'], predicted, offsets[i], starts[i]) if single else None
                    gold, representable = token_span(offsets[i], int(starts[i]), row['left'], row['right'], masks[i])
                    available = actual is not None
                    predicted_masks.append(predicted if available else torch.zeros_like(predicted))
                    gold_masks.append(gold)
                    flags.append((available, actual == row['text'][row['left']:row['right']], representable))
                sentence = route.pool(vectors, masks).cpu()
                predicted_features = route.pool(vectors, torch.stack(predicted_masks)).cpu()
                gold_features = route.pool(vectors, torch.stack(gold_masks)).cpu()
                with torch.inference_mode():
                    pred_scores = head(torch.cat([sentence, predicted_features], dim=-1)).sigmoid().flatten().tolist()
                    gold_scores = head(torch.cat([sentence, gold_features], dim=-1)).sigmoid().flatten().tolist()
                for row, (available, exact, representable), pred_score, gold_score in zip(batch, flags, pred_scores, gold_scores):
                    pred_correct = available and (pred_score >= .5) == bool(row['label'])
                    rows.append({'text_sha256': row['text_sha256'], 'label': row['label'],
                                 'gold_representable': representable, 'predicted_span_available': available,
                                 'predicted_span_exact': exact, 'predicted_type_correct': pred_correct,
                                 'predicted_span_and_type_correct': bool(exact and pred_correct),
                                 'predicted_person_probability': pred_score if available else None,
                                 'oracle_type_correct': (gold_score >= .5) == bool(row['label'])})
                print(json.dumps({'part': group, 'processed': min(offset + 8, len(cases)), 'total': len(cases)}), flush=True)
            results[group] = {'summary': summarize(rows), 'rows': rows}
        if runtime.WORKING_CHECKPOINT.exists():
            raise ValueError('Unexpected working individual')
    if any(runtime.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected source changed')
    result = {'results': results, 'source_sha256': hashes, 'seconds': time.perf_counter() - started,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['News and relation data, not natural memory observations.',
                              'Both evaluation sets were inspected before development; model pretraining overlap unknown.',
                              'Locator has a person-name objective, not a complete multi-type subject detector.',
                              'Gold span comes from annotations that may be incomplete or incorrect.',
                              'Type correct with a wrong span is not correct subject understanding.',
                              'No identity linking, writing, persistence, or authorization evaluated.',
                              'DuIE mirror license unspecified; no source text exported.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({name: value['summary'] for name, value in results.items()}), flush=True)


if __name__ == '__main__':
    main()
