"""Audit local lookahead for distinguishing short names from longer prefixes."""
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
from scripts.deepseek_spora_entity_span_probe import OUT as PRIOR, classify
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from spora.language_training import atomic_save

OUT = ROOT / 'runs/deepseek-spora-span-lookahead-20261116'
FAMILIES = {'train': (('小林', '远'), ('阿宁', '琪'), ('小赵', '阳'), ('阿禾', '然')),
            'cal': (('小敏', '宇'), ('阿舟', '晴')),
            'test': (('小斌', '然'), ('阿康', '明'), ('小蕾', '琪'), ('阿晨', '宇'))}
TEMPLATES = {
    'train': (('{a}喜欢喝什么？', 1), ('请查询{a}的居住地。', 1),
              ('告诉我{a}的饮品偏好。', 1), ('{a}和{b}各自住哪里？', 2)),
    'cal': (('请说说{a}最爱的水果。', 1), ('{a}目前居住在哪儿？', 1),
            ('请分别查询{a}与{b}的喜好。', 2)),
    'test': (('我想了解{a}的饮料偏好。', 1), ('{a}的居所在哪个城市？', 1),
             ('请告诉我{a}平时喝什么。', 1), ('查询{a}和{b}的喜好。', 2),
             ('{a}跟{b}分别住哪儿？', 2)),
}
OBSERVED_CASES = (('小悠然喜欢喝什么？', ('小悠然',)),)
SEED = 61083


def lookahead(x):
    """Add next two token states, with zero padding after the sequence."""
    if x.ndim != 2 or not x.is_floating_point():
        raise ValueError('Expected floating [tokens, width]')
    if not len(x):
        raise ValueError('Empty sequence')
    normalized = F.layer_norm(x.float(), (x.shape[-1],))
    padded = torch.cat((normalized, normalized.new_zeros((2, x.shape[-1]))), dim=0)
    return torch.cat((padded[:-2], padded[1:-1], padded[2:]), dim=-1)


def make_examples(split):
    rows = []
    for first, suffix in FAMILIES[split]:
        longer = first + suffix
        for template, count in TEMPLATES[split]:
            for name, other in ((first, longer), (longer, first)):
                text = template.format(a=name, b=other)
                start_a = text.index(name)
                spans = [[start_a, start_a + len(name)]]
                if count == 2:
                    start_b = text.index(other, start_a + len(name))
                    spans.append([start_b, start_b + len(other)])
                rows.append({'text': text, 'spans': spans, 'expected_single': count == 1})
    return rows


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    splits = {key: make_examples(key) for key in ('train', 'cal', 'test')}
    splits['observed'] = [{'text': text, 'spans': [[text.index(name), text.index(name) + len(name)] for name in names],
                           'expected_single': len(names) == 1} for text, names in OBSERVED_CASES]
    sets = {key: {row['text'] for row in values} for key, values in splits.items()}
    if any(len(sets[key]) != len(values) for key, values in splits.items()) or any(
            sets[a] & sets[b] for i, a in enumerate(sets) for b in list(sets)[i + 1:]):
        raise ValueError('Duplicate or overlapping examples')
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt', 'prior': PRIOR / 'gate.pt', 'prior_report': PRIOR / 'result.json'}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    prior_report = json.loads(paths['prior_report'].read_text(encoding='utf-8'))
    prior = torch.load(paths['prior'], map_location='cpu', weights_only=True)
    if (hashes['base'] != base.WEIGHT_SHA or hashes['prior'] != prior_report['gate_sha256']
            or prior['source_sha256'] != {key: hashes[key] for key in ('base', 'layer6', 'layer12')}
            or prior['feature'] != 'final'):
        raise ValueError('Prior model binding mismatch')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    previous_gate = nn.Linear(model.config.hidden_size, 1).eval()
    previous_gate.load_state_dict(prior['state'], strict=True)
    values = {key: [] for key in splits}
    with torch.inference_mode():
        for key, cases in splits.items():
            for row in cases:
                encoded = tokenizer(row['text'], return_tensors='pt', return_offsets_mapping=True, add_special_tokens=False)
                offsets = encoded.pop('offset_mapping')[0].tolist()
                token_labels = [any(left < end and right > start for start, end in row['spans'])
                                for left, right in offsets]
                outputs = model.model(**{k: v.to('cuda') for k, v in encoded.items()},
                                      use_cache=False, return_dict=True)
                raw = outputs.last_hidden_state[0].float().cpu()
                features = lookahead(raw)
                old_prob = previous_gate(F.layer_norm(raw, (raw.shape[-1],))).squeeze(-1).sigmoid().tolist()
                values[key].append({'row': row, 'offsets': offsets, 'labels': token_labels,
                                    'features': features, 'old_prob': old_prob})
            print(json.dumps({'split': key, 'cases': len(cases)}), flush=True)
    train_x = torch.cat([item['features'] for item in values['train']])
    train_y = torch.tensor([label for item in values['train'] for label in item['labels']], dtype=torch.float32)
    gate = nn.Linear(train_x.shape[-1], 1)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=0.001, weight_decay=0.01)
    pos_weight = (len(train_y) - train_y.sum()) / train_y.sum()
    for _ in range(400):
        logits = gate(train_x).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, train_y, pos_weight=pos_weight) + .001 * gate.weight.square().sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    gate.eval()
    with torch.inference_mode():
        for items in values.values():
            for item in items:
                item['new_prob'] = gate(item['features']).squeeze(-1).sigmoid().tolist()

    def measure(items, key, threshold):
        rows = []
        for item in items:
            spans = classify(item[key], threshold)
            chars = [[item['offsets'][span[0]][0], item['offsets'][span[-1]][1]] for span in spans]
            source = item['row']
            rows.append({'text': source['text'], 'expected_spans': source['spans'], 'predicted_spans': chars,
                         'expected_single': source['expected_single'],
                         'exact_single': source['expected_single'] and chars == source['spans'],
                         'unsupported_accepted': not source['expected_single'] and len(chars) == 1})
        return {'single_cases': sum(row['expected_single'] for row in rows),
                'single_exact': sum(row['exact_single'] for row in rows),
                'unsupported_cases': sum(not row['expected_single'] for row in rows),
                'unsupported_accepted_single': sum(row['unsupported_accepted'] for row in rows), 'rows': rows}

    thresholds = sorted({prob for item in values['cal'] for prob in item['new_prob']}) + [math.nextafter(1., math.inf)]
    choices = []
    for threshold in thresholds:
        scored = measure(values['cal'], 'new_prob', threshold)
        if scored['unsupported_accepted_single'] == 0:
            choices.append((scored['single_exact'], threshold))
    if not choices:
        raise ValueError('Cannot calibrate')
    _, threshold = max(choices)
    results = {key: {'prior': measure(values[key], 'old_prob', prior['threshold']),
                     'lookahead': measure(values[key], 'new_prob', threshold)} for key in ('cal', 'test', 'observed')}
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    OUT.mkdir()
    output = OUT / 'gate.pt'
    atomic_save({'format': 'spora-research-lookahead-span-v1', 'state': gate.state_dict(),
                 'threshold': threshold, 'source_sha256': hashes}, output)
    report = {'threshold': threshold, 'results': results, 'source_sha256': hashes, 'gate_sha256': base.sha(output),
              'training_examples': splits['train'], 'calibration_examples': splits['cal'],
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Synthetic short-name and extended-name pairs; no open-world guarantee.',
                              'Training labels use explicit name spans; prediction does not.',
                              'The observed 小悠然 case was inspected before designing the experiment.',
                              'Some test names appeared in earlier experiments; question strings are split-disjoint.',
                              'Threshold selected on small calibration set, with no non-name negatives.',
                              'No intent, identity binding, memory writing or generated response.']}
    with (OUT / 'result.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'threshold': threshold, 'summary': {
        key: {mode: {k: val[k] for k in ('single_cases', 'single_exact', 'unsupported_cases', 'unsupported_accepted_single')}
              for mode, val in modes.items()} for key, modes in results.items()}}), flush=True)


if __name__ == '__main__':
    main()
