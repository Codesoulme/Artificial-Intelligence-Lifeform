"""Evaluate calibrated low-confidence expansion of predicted name spans.

The probe is experimental and is not wired into memory routing.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]
import torch
from torch import nn
from torch.nn import functional as F
from scripts import deepseek_local_baseline as base
from scripts.deepseek_spora_entity_span_probe import OUT as PROBE, classify, runs
from scripts.deepseek_spora_entity_span_stress import CASES as OLD_CASES, locate
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate

OUT = ROOT / 'runs/deepseek-spora-entity-boundary-probe-20261116.json'
DEV_NAMES = ('小宇', '阿莉', '小博', '阿乔')
DEV_TEMPLATES = (
    ('能告诉我{a}现在住哪儿吗？', 1), ('请说说{a}最喜欢什么水果。', 1),
    ('{a}平常喝哪种饮料？', 1), ('{a}和{b}各自住在哪里？', 2),
    ('比较{a}与{b}的饮品。', 2), ('请告诉我{a}、{b}的住处。', 2),
)
NEW_CASES = (
    ('能说说阿峰目前住在什么地方吗？', ('阿峰',), True),
    ('你知道小雯喜欢喝哪种饮料吗？', ('小雯',), True),
    ('请查阿诺的居住地。', ('阿诺',), True),
    ('关于小玲，她喜欢什么水果？', ('小玲',), True),
    ('小珊过去住在哪儿？', ('小珊',), True),
    ('不要查询阿涛的偏好。', ('阿涛',), True),
    ('小雯和阿峰分别住在哪里？', ('小雯', '阿峰'), False),
    ('请对比阿诺与小玲的饮品。', ('阿诺', '小玲'), False),
    ('小珊住哪儿，阿涛又喜欢什么？', ('小珊', '阿涛'), False),
    ('阿峰、小雯、小玲住在哪里？', ('阿峰', '小雯', '小玲'), False),
    ('她最喜欢哪种饮品？', (), False),
    ('回忆一下今天的天气。', (), False),
    ('小雯以前喝茶，小雯现在喝什么？', ('小雯', '小雯'), False),
    ('阿峰喜欢什么，阿峰住在哪里？', ('阿峰', '阿峰'), False),
)


def expand(scores, high, low):
    """Keep low-score contiguous runs only when they contain a high-score token."""
    if not 0 <= low <= high <= 1:
        raise ValueError('Invalid thresholds')
    return [span for span in runs([i for i, score in enumerate(scores) if score >= low])
            if any(scores[index] >= high for index in span)]


def dev_cases():
    rows = []
    for i, name in enumerate(DEV_NAMES):
        other = DEV_NAMES[(i + 1) % len(DEV_NAMES)]
        for template, count in DEV_TEMPLATES:
            rows.append((template.format(a=name, b=other), (name,) if count == 1 else (name, other), count == 1))
    return rows


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt', 'gate': PROBE / 'gate.pt', 'report': PROBE / 'result.json'}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    report = json.loads(paths['report'].read_text(encoding='utf-8'))
    data = torch.load(paths['gate'], map_location='cpu', weights_only=True)
    if (hashes['base'] != base.WEIGHT_SHA or hashes['gate'] != report['gate_sha256']
            or data['source_sha256'] != {key: hashes[key] for key in ('base', 'layer6', 'layer12')}):
        raise ValueError('Gate provenance mismatch')
    original_cal = [(row['text'], row['expected_spans'], row['entity_count'] == 1)
                    for row in report['calibration_examples']]
    development = [(text, locate(text, names), single) for text, names, single in dev_cases()]
    old = [(text, locate(text, names), single) for text, names, single in OLD_CASES]
    new = [(text, locate(text, names), single) for text, names, single in NEW_CASES]
    groups = {'calibration': original_cal + development, 'old_stress': old, 'new_stress': new}
    sets = {key: {row[0] for row in values} for key, values in groups.items()}
    if any(sets[a] & sets[b] for a, b in (('calibration', 'old_stress'), ('calibration', 'new_stress'), ('old_stress', 'new_stress'))):
        raise ValueError('Evaluation groups overlap')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    gate = nn.Linear(model.config.hidden_size, 1).eval()
    gate.load_state_dict(data['state'], strict=True)
    scored = {}
    with torch.inference_mode():
        for group, cases in groups.items():
            scored[group] = []
            for text, expected, single in cases:
                encoded = tokenizer(text, return_tensors='pt', return_offsets_mapping=True, add_special_tokens=False)
                offsets = encoded.pop('offset_mapping')[0].tolist()
                output = model.model(**{key: value.to('cuda') for key, value in encoded.items()},
                                     output_hidden_states=True, use_cache=False, return_dict=True)
                raw = output.hidden_states[1] if data['feature'] == 'early' else output.last_hidden_state
                feature = F.layer_norm(raw[0].float(), (model.config.hidden_size,)).cpu()
                probabilities = gate(feature).squeeze(-1).sigmoid().tolist()
                scored[group].append({'text': text, 'expected_spans': [list(span) for span in expected],
                                      'expected_single': single, 'offsets': offsets, 'scores': probabilities})
            print(json.dumps({'group': group, 'cases': len(cases)}), flush=True)
    high = data['threshold']
    def evaluate(rows, low):
        outcomes = []
        for row in rows:
            spans = expand(row['scores'], high, low)
            chars = [[row['offsets'][span[0]][0], row['offsets'][span[-1]][1]] for span in spans]
            outcomes.append({'text': row['text'], 'expected_single': row['expected_single'],
                             'expected_spans': row['expected_spans'], 'predicted_spans': chars,
                             'exact_single': row['expected_single'] and chars == row['expected_spans'],
                             'false_single': not row['expected_single'] and len(chars) == 1})
        return {'single_cases': sum(row['expected_single'] for row in outcomes),
                'single_exact': sum(row['exact_single'] for row in outcomes),
                'unsupported_cases': sum(not row['expected_single'] for row in outcomes),
                'unsupported_accepted_single': sum(row['false_single'] for row in outcomes), 'rows': outcomes}
    choices = []
    for low in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, high]:
        if low > high:
            continue
        result = evaluate(scored['calibration'], low)
        if result['unsupported_accepted_single'] == 0:
            choices.append((result['single_exact'], low))
    if not choices:
        raise ValueError('No safe calibration candidate')
    _, low = max(choices)
    results = {group: {'baseline': evaluate(rows, high), 'expanded': evaluate(rows, low)}
               for group, rows in scored.items()}
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    result = {'high_threshold': high, 'selected_low_threshold': low, 'results': results,
              'source_sha256': hashes, 'seconds': time.perf_counter() - started,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Development examples were designed after inspecting a previous failure.',
                              'Original stress cases were inspected before this experiment.',
                              'New stress cases are small and hand-authored; no open-world guarantee.',
                              'Offsets are evaluation labels; selection is based on predicted probabilities.',
                              'A single span does not establish read intent, identity, relation or truth.',
                              'No generated answer, memory persistence, or actual routing.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'high': high, 'low': low, 'summary': {
        group: {mode: {key: item[key] for key in ('single_cases', 'single_exact', 'unsupported_cases',
                                                   'unsupported_accepted_single')}
                for mode, item in modes.items()} for group, modes in results.items()}}), flush=True)


if __name__ == '__main__':
    main()
