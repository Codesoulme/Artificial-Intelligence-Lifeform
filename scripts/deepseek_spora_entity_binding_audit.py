"""Audit frozen-feature entity binding against known and unknown names.

Record-side entity spans are supplied. Query-side spans come from the saved
experimental locator. Similarity is not a proof of identity.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]
import torch
from torch import nn
from torch.nn import functional as F
from scripts import deepseek_local_baseline as base
from scripts.deepseek_spora_dense_route_diagnostic import RECORDS, NEW_RECORDS
from scripts.deepseek_spora_entity_span_probe import OUT as SPAN, classify
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from scripts.deepseek_spora_span_lookahead_probe import OUT as LOOKAHEAD, lookahead

OUT = ROOT / 'runs/deepseek-spora-entity-binding-audit-20261116.json'
DEV_SUBJECTS = {'a': '小雅', 'b': '阿泽', 'c': '小伊', 'd': '阿米'}
TEST_SUBJECTS = {'e': '小琴', 'f': '阿航', 'g': '小悠', 'h': '阿星'}
DEV_QUERIES = (
    ('小雅喜欢喝什么？', 'a'), ('小雅住在哪里？', 'a'),
    ('阿泽喜欢喝什么？', 'b'), ('阿泽住在哪里？', 'b'),
    ('小伊喜欢喝什么？', 'c'), ('小伊住在哪里？', 'c'),
    ('阿米喜欢喝什么？', 'd'), ('阿米住在哪里？', 'd'),
    ('小雅儿喜欢喝什么？', None), ('阿泽明住在哪里？', None),
    ('小雪喜欢喝什么？', None), ('阿宁住在哪里？', None),
)
TEST_QUERIES = (
    ('小琴偏爱的饮品是什么？', 'e'), ('小琴住在什么地方？', 'e'),
    ('阿航平时爱喝什么？', 'f'), ('阿航的居住地在哪里？', 'f'),
    ('小悠最喜欢喝哪种饮料？', 'g'), ('小悠生活在哪个城市？', 'g'),
    ('阿星爱喝什么饮品？', 'h'), ('阿星现在住哪儿？', 'h'),
    ('小琴儿喜欢喝什么？', None), ('阿航明住在哪里？', None),
    ('小悠然喜欢喝什么？', None), ('阿星宇住在哪里？', None),
    ('小晴平时爱喝什么？', None), ('阿楠的居住地在哪里？', None),
)


def tokens_overlapping(offsets, start, end):
    return [i for i, (left, right) in enumerate(offsets) if left < end and right > start]


def main(output=OUT, lookahead_gate=False):
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt', 'span': SPAN / 'gate.pt', 'span_report': SPAN / 'result.json'}
    if lookahead_gate:
        paths['lookahead'] = LOOKAHEAD / 'gate.pt'
        paths['lookahead_report'] = LOOKAHEAD / 'result.json'
    hashes = {key: base.sha(path) for key, path in paths.items()}
    span_data = torch.load(paths['span'], map_location='cpu', weights_only=True)
    span_report = json.loads(paths['span_report'].read_text(encoding='utf-8'))
    if (hashes['base'] != base.WEIGHT_SHA or hashes['span'] != span_report['gate_sha256']
            or span_data['source_sha256'] != {key: hashes[key] for key in ('base', 'layer6', 'layer12')}
            or span_data['feature'] != 'final'):
        raise ValueError('Feature provenance mismatch')
    if lookahead_gate:
        new_data = torch.load(paths['lookahead'], map_location='cpu', weights_only=True)
        new_report = json.loads(paths['lookahead_report'].read_text(encoding='utf-8'))
        if (new_data['format'] != 'spora-research-lookahead-span-v1'
                or hashes['lookahead'] != new_report['gate_sha256']
                or new_data['source_sha256'] != {'base': hashes['base'], 'layer6': hashes['layer6'],
                                                  'layer12': hashes['layer12'], 'prior': hashes['span'],
                                                  'prior_report': hashes['span_report']}):
            raise ValueError('Lookahead gate provenance mismatch')
        span_data = new_data
    if {q for q, _ in DEV_QUERIES} & {q for q, _ in TEST_QUERIES}:
        raise ValueError('Calibration and test questions overlap')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    gate = nn.Linear(model.config.hidden_size * (3 if lookahead_gate else 1), 1).eval()
    gate.load_state_dict(span_data['state'], strict=True)

    def features(text):
        encoded = tokenizer(text, return_tensors='pt', return_offsets_mapping=True, add_special_tokens=False)
        offsets = encoded.pop('offset_mapping')[0].tolist()
        outputs = model.model(**{k: v.to('cuda') for k, v in encoded.items()}, output_hidden_states=True,
                              use_cache=False, return_dict=True)
        return offsets, outputs.hidden_states[1][0].float().cpu(), outputs.last_hidden_state[0].float().cpu()

    def bank(records, subjects):
        vectors = {key: [] for key in subjects}
        for key, text in records:
            subject_id = key.split('_')[0]
            name = subjects[subject_id]
            if text.count(name) != 1:
                raise ValueError('Expected one record-side name span')
            start = text.index(name)
            offsets, early, _ = features(text)
            positions = tokens_overlapping(offsets, start, start + len(name))
            if not positions:
                raise ValueError('Missing record-side entity tokens')
            vectors[subject_id].append(F.normalize(early[positions].mean(0), dim=-1))
        keys = list(subjects)
        return keys, torch.stack([F.normalize(torch.stack(vectors[key]).mean(0), dim=-1) for key in keys])

    def evaluate(queries, records, subjects):
        keys, matrix = bank(records, subjects)
        result = []
        for text, expected in queries:
            offsets, early, final = features(text)
            gate_input = lookahead(final) if lookahead_gate else F.layer_norm(final, (final.shape[-1],))
            probs = gate(gate_input).squeeze(-1).sigmoid().tolist()
            spans = classify(probs, span_data['threshold'])
            row = {'question': text, 'expected_entity': expected,
                   'span_count': len(spans), 'predicted_span': None, 'selected_entity': None, 'similarity': None}
            if len(spans) == 1:
                span = spans[0]
                row['predicted_span'] = [offsets[span[0]][0], offsets[span[-1]][1]]
                vec = F.normalize(early[span].mean(0), dim=-1)
                similarities = matrix @ vec
                winner = int(similarities.argmax())
                row['selected_entity'] = keys[winner]
                row['similarity'] = float(similarities[winner])
            result.append(row)
        return result

    with torch.inference_mode():
        dev = evaluate(DEV_QUERIES, RECORDS, DEV_SUBJECTS)
        print(json.dumps({'phase': 'calibration', 'cases': len(dev)}), flush=True)
        test = evaluate(TEST_QUERIES, NEW_RECORDS, TEST_SUBJECTS)
    negatives = [row['similarity'] for row in dev if row['expected_entity'] is None and row['similarity'] is not None]
    if not negatives:
        raise ValueError('Calibration requires detected unknown names')
    threshold = math.nextafter(max(negatives), math.inf)
    for row in dev + test:
        row['accepted'] = row['similarity'] is not None and row['similarity'] >= threshold
        row['correct'] = row['accepted'] and row['expected_entity'] is not None and row['selected_entity'] == row['expected_entity']
    def summarize(rows):
        return {'known_cases': sum(row['expected_entity'] is not None for row in rows),
                'known_correct': sum(row['correct'] for row in rows),
                'known_rejected': sum(row['expected_entity'] is not None and not row['accepted'] for row in rows),
                'known_wrong_accepted': sum(row['expected_entity'] is not None and row['accepted'] and not row['correct'] for row in rows),
                'unknown_cases': sum(row['expected_entity'] is None for row in rows),
                'unknown_accepted': sum(row['expected_entity'] is None and row['accepted'] for row in rows)}
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    calibration_summary = summarize(dev)
    result = {'threshold': threshold, 'lookahead_gate': lookahead_gate,
              'calibration_usable': calibration_summary['known_correct'] > 0,
              'threshold_above_theoretical_cosine_max': threshold > 1.0,
              'calibration': calibration_summary, 'test': summarize(test),
              'calibration_rows': dev, 'test_rows': test, 'source_sha256': hashes,
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Record-side subject spans supplied explicitly; no autonomous observation parsing.',
                              'Question span locator is experimental and can output partial names.',
                              'Similarity threshold calibrated on four unknown names; no statistical reliability guarantee.',
                              'Names, facts and questions are hand-authored; some have been used in earlier development.',
                              'Does not test intent, relation binding, time ordering, persistent storage or generated answers.']}
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'threshold': threshold, 'calibration': result['calibration'], 'test': result['test']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--lookahead-gate', action='store_true')
    args = parser.parse_args()
    main(args.output, args.lookahead_gate)
