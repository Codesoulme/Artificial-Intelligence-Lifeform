"""Train and audit a token-level single-entity detector on frozen features.

Names and offsets label training examples only. Runtime predictions use token
features and a fixed calibration threshold, never known name strings.
"""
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
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from spora.language_training import atomic_save

OUT = ROOT / 'runs/deepseek-spora-entity-span-probe-20261116'
NAMES = {'train': ('小林', '阿宁', '小赵', '小郑', '小薇', '阿澈', '小芮', '阿禾'),
         'cal': ('小敏', '阿舟', '小乐', '阿若'),
         'test': ('小岑', '阿楠', '小茵', '阿诺')}
TEMPLATES = {
    'train': (('{a}喜欢喝什么？', 1), ('请查询{a}的居住地。', 1),
              ('告诉我{a}的饮品偏好。', 1), ('{a}最喜欢什么水果？', 1),
              ('请分别查询{a}和{b}的饮品。', 2), ('{a}与{b}住在哪里？', 2),
              ('比较{a}和{b}的喜好。', 2), ('{a}以及{b}各爱喝什么？', 2)),
    'cal': (('请说说{a}喜欢什么饮料。', 1), ('{a}目前居住在哪儿？', 1),
            ('我想知道{a}最爱的水果。', 1), ('{a}平时爱喝什么？', 1),
            ('请分别告诉我{a}与{b}的住址。', 2), ('{a}和{b}都喜欢什么？', 2),
            ('先查询{a}，再查询{b}。', 2), ('{a}以及{b}的地址分别是什么？', 2)),
    'test': (('我想了解{a}的饮料偏好。', 1), ('{a}的居所在哪个城市？', 1),
             ('麻烦查一下{a}平时爱吃的水果。', 1), ('现在{a}喜欢喝哪种？', 1),
             ('查询{a}和{b}的喜好。', 2), ('{a}跟{b}各自住哪儿？', 2),
             ('对照{a}与{b}的饮品记录。', 2), ('{a}喜欢喝什么，{b}又喜欢什么？', 2),
             ('请同时说出{a}、{b}的偏好。', 2)),
}
SEED = 77308


def make_rows(split):
    names = NAMES[split]
    rows = []
    for i, first in enumerate(names):
        second = names[(i + 1) % len(names)]
        for template, count in TEMPLATES[split]:
            text = template.format(a=first, b=second)
            names_in_text = [first] + ([second] if count == 2 else [])
            spans = []
            for name in names_in_text:
                if text.count(name) != 1:
                    raise ValueError('Ambiguous example name')
                start = text.index(name)
                spans.append((start, start + len(name)))
            rows.append({'text': text, 'expected_spans': spans, 'entity_count': count})
    return rows


def runs(indices):
    groups = []
    for index in indices:
        if groups and index == groups[-1][-1] + 1:
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups


def classify(scores, threshold):
    return runs([i for i, score in enumerate(scores) if score >= threshold])


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    splits = {key: make_rows(key) for key in ('train', 'cal', 'test')}
    text_sets = {key: {row['text'] for row in values} for key, values in splits.items()}
    if any(len(text_sets[key]) != len(splits[key]) for key in splits) or any(
            text_sets[a] & text_sets[b] for a, b in (('train', 'cal'), ('train', 'test'), ('cal', 'test'))):
        raise ValueError('Overlapping or duplicate question')
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt'}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    if hashes['base'] != base.WEIGHT_SHA:
        raise ValueError('Unexpected base weight')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    model.requires_grad_(False)
    rows = [row for split in ('train', 'cal', 'test') for row in splits[split]]
    features = {'early': [], 'final': []}
    with torch.inference_mode():
        for i, row in enumerate(rows):
            encoded = tokenizer(row['text'], return_tensors='pt', return_offsets_mapping=True, add_special_tokens=False)
            offsets = encoded.pop('offset_mapping')[0].tolist()
            labels = [any(left < end and right > start for start, end in row['expected_spans'])
                      for left, right in offsets]
            gold = runs([index for index, label in enumerate(labels) if label])
            row['token_labels'] = labels
            row['representable'] = len(gold) == row['entity_count']
            if not row['representable']:
                raise ValueError(f'Unrepresentable name annotations: {row["text"]!r}')
            outputs = model.model(**{key: value.to('cuda') for key, value in encoded.items()},
                                  output_hidden_states=True, use_cache=False, return_dict=True)
            features['early'].append(F.layer_norm(outputs.hidden_states[1][0].float(), (model.config.hidden_size,)).cpu())
            features['final'].append(F.layer_norm(outputs.last_hidden_state[0].float(), (model.config.hidden_size,)).cpu())
            if (i + 1) % 64 == 0:
                print(json.dumps({'prepared': i + 1, 'total': len(rows)}), flush=True)
    n_train, n_cal = len(splits['train']), len(splits['cal'])
    probes = {}
    for kind, values in features.items():
        train_x = torch.cat(values[:n_train])
        train_y = torch.tensor([label for row in rows[:n_train] for label in row['token_labels']], dtype=torch.float32)
        gate = nn.Linear(train_x.shape[-1], 1)
        optimizer = torch.optim.AdamW(gate.parameters(), lr=0.001, weight_decay=0.01)
        weight = (len(train_y) - train_y.sum()) / train_y.sum()
        for _ in range(400):
            logits = gate(train_x).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, train_y, pos_weight=weight) + .001 * gate.weight.square().sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            probabilities = [gate(x).squeeze(-1).sigmoid().tolist() for x in values[n_train:]]
        cal_rows = rows[n_train:n_train + n_cal]
        cal_probs = probabilities[:n_cal]
        candidate_thresholds = sorted({score for values in cal_probs for score in values})
        candidate_thresholds = [0.] + candidate_thresholds + [math.nextafter(1., math.inf)]
        choices = []
        for threshold in candidate_thresholds:
            predictions = [classify(probs, threshold) for probs in cal_probs]
            false_single = sum(row['entity_count'] != 1 and len(spans) == 1 for row, spans in zip(cal_rows, predictions))
            exact = sum(row['entity_count'] == 1 and len(spans) == 1 and
                        spans[0] == [i for i, label in enumerate(row['token_labels']) if label]
                        for row, spans in zip(cal_rows, predictions))
            if false_single == 0:
                choices.append((exact, threshold))
        exact, threshold = max(choices)
        probes[kind] = {'gate': gate, 'threshold': threshold, 'cal_single_exact': exact,
                        'test_probs': probabilities[n_cal:]}
    selected = max(probes, key=lambda kind: (probes[kind]['cal_single_exact'], kind))
    winner = probes[selected]
    test_rows = []
    for row, probs in zip(splits['test'], winner['test_probs']):
        spans = classify(probs, winner['threshold'])
        gold = [i for i, label in enumerate(row['token_labels']) if label]
        test_rows.append({**row, 'predicted_spans': spans, 'predicted_single': len(spans) == 1,
                          'exact_single': row['entity_count'] == 1 and len(spans) == 1 and spans[0] == gold})
    summary = {'selected_feature': selected, 'threshold': winner['threshold'],
               'counts': {key: len(value) for key, value in splits.items()},
               'cal_single_exact': winner['cal_single_exact'],
               'test_single_count': sum(row['entity_count'] == 1 for row in test_rows),
               'test_single_exact': sum(row['exact_single'] for row in test_rows),
               'test_multi_count': sum(row['entity_count'] != 1 for row in test_rows),
               'test_multi_accepted_as_single': sum(row['entity_count'] != 1 and row['predicted_single'] for row in test_rows)}
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    OUT.mkdir()
    path = OUT / 'gate.pt'
    atomic_save({'format': 'spora-research-entity-span-v1', 'state': winner['gate'].state_dict(),
                 'threshold': winner['threshold'], 'feature': selected, 'source_sha256': hashes}, path)
    report = {'summary': summary, 'test_rows': test_rows, 'training_examples': splits['train'],
              'calibration_examples': splits['cal'], 'source_sha256': hashes, 'gate_sha256': base.sha(path),
              'candidate_calibration': {kind: {'threshold': item['threshold'], 'single_exact': item['cal_single_exact']}
                                        for kind, item in probes.items()},
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Names and question templates are synthetic, disjoint by split but highly correlated.',
                              'Token labels use oracle name character spans during training and evaluation.',
                              'Threshold and feature chosen on the same small calibration split.',
                              'Single-span prediction does not establish identity, intent, relation or memory availability.',
                              'No persistent update, generation or open-world evaluation.']}
    with (OUT / 'result.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
