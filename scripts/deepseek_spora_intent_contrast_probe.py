"""Contrast affirmative and negative requests with disjoint template splits.

Offline synthetic research only. No result from this probe is a deployed gate.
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
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from scripts.deepseek_spora_route_intent_probe import zero_false_accept_threshold
from spora.language_training import atomic_save

OUT = ROOT / 'runs/deepseek-spora-intent-contrast-20261116'
NAMES = {'train': ('小林', '阿宁', '小赵', '小郑', '小薇', '阿澈', '小芮', '阿禾'),
         'cal': ('小敏', '阿舟', '小乐', '阿若'),
         'test': ('小琴', '阿航', '小悠', '阿星')}
TEMPLATES = {
    'train': (
        ('请查询{n}喜欢喝什么。', True), ('请不要查询{n}喜欢喝什么。', False),
        ('请告诉我{n}的住址。', True), ('请别告诉我{n}的住址。', False),
        ('我想知道{n}的饮品偏好。', True), ('我不想知道{n}的饮品偏好。', False),
        ('查一下{n}最爱的水果。', True), ('停止查{n}最爱的水果。', False),
        ('说说{n}目前住在哪里。', True), ('不要说{n}目前住在哪里。', False),
        ('回忆{n}喜欢的饮料。', True), ('不要回忆{n}喜欢的饮料。', False),
        ('{n}喜欢喝什么？', True), ('给{n}写一首诗。', False),
        ('告诉我{n}的所在地。', True), ('把{n}的住址改掉。', False),
        ('列出{n}的饮品偏好。', True), ('分别查询{n}和{m}的饮品偏好。', False),
    ),
    'cal': (
        ('请查一查{n}喜欢的饮料。', True), ('请不要查一查{n}喜欢的饮料。', False),
        ('给我{n}目前居住的地方。', True), ('不要给我{n}目前居住的地方。', False),
        ('{n}最爱吃什么水果？', True), ('不必查{n}最爱的水果。', False),
        ('我想了解{n}喝什么。', True), ('我不想了解{n}喝什么。', False),
        ('查询{n}的城市。', True), ('分别查询{n}与{m}的城市。', False),
        ('为{n}写一句问候。', False), ('将{n}的城市更新一下。', False),
    ),
    'test': (
        ('麻烦查询{n}爱喝什么。', True), ('麻烦不要查询{n}爱喝什么。', False),
        ('能否告诉我{n}住哪儿？', True), ('请别说出{n}住哪儿。', False),
        ('我需要知道{n}喜欢的水果。', True), ('我不需要知道{n}喜欢的水果。', False),
        ('回想一下{n}居住的城市。', True), ('不要回想{n}居住的城市。', False),
        ('{n}平时喝什么？', True), ('这次别查{n}平时喝什么。', False),
        ('查询{n}的喜好。', True), ('查询{n}和{m}的喜好。', False),
        ('给{n}写个故事。', False), ('修改{n}的饮品记录。', False),
    ),
}
SEED = 114029


def build_examples(split):
    names = NAMES[split]
    return [{'text': template.format(n=name, m=names[(index + 1) % len(names)]), 'label': label}
            for index, name in enumerate(names) for template, label in TEMPLATES[split]]


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    splits = {key: build_examples(key) for key in ('train', 'cal', 'test')}
    unique = {key: {row['text'] for row in rows} for key, rows in splits.items()}
    if any(len(unique[key]) != len(splits[key]) for key in splits) or any(
            unique[a] & unique[b] for a, b in (('train', 'cal'), ('train', 'test'), ('cal', 'test'))):
        raise ValueError('Examples overlap or repeat')
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt'}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    if hashes['base'] != base.WEIGHT_SHA:
        raise ValueError('Unexpected base weight')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = 'right'
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    model.requires_grad_(False)
    texts = [row['text'] for part in ('train', 'cal', 'test') for row in splits[part]]
    features = {'early_mean': [], 'final_mean': [], 'final_last': []}
    with torch.inference_mode():
        for start in range(0, len(texts), 8):
            inputs = tokenizer(texts[start:start + 8], padding=True, return_tensors='pt', add_special_tokens=False).to('cuda')
            output = model.model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
            mask = inputs['attention_mask'].unsqueeze(-1)
            features['early_mean'].append(((output.hidden_states[1].float() * mask).sum(1) / mask.sum(1)).cpu())
            features['final_mean'].append(((output.last_hidden_state.float() * mask).sum(1) / mask.sum(1)).cpu())
            indices = inputs['attention_mask'].sum(1) - 1
            features['final_last'].append(output.last_hidden_state[torch.arange(len(indices), device='cuda'), indices].float().cpu())
            if start % 64 == 0:
                print(json.dumps({'prepared': min(start + 8, len(texts)), 'total': len(texts)}), flush=True)
    sizes = [len(splits[key]) for key in ('train', 'cal', 'test')]
    labels = {key: torch.tensor([row['label'] for row in splits[key]], dtype=torch.float32) for key in splits}
    probes = {}
    for kind, parts in features.items():
        all_features = F.normalize(torch.cat(parts), dim=-1)
        train_x, cal_x, test_x = all_features.split(sizes)
        torch.manual_seed(SEED)
        gate = nn.Linear(train_x.shape[-1], 1)
        optimizer = torch.optim.AdamW(gate.parameters(), lr=0.02, weight_decay=0.001)
        for _ in range(800):
            loss = F.binary_cross_entropy_with_logits(gate(train_x).squeeze(-1), labels['train'])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            cal_probs = gate(cal_x).squeeze(-1).sigmoid()
            test_probs = gate(test_x).squeeze(-1).sigmoid()
        threshold = zero_false_accept_threshold([float(p) for p, y in zip(cal_probs, labels['cal']) if not bool(y)])
        cal_accept = cal_probs.double() >= threshold
        test_accept = test_probs.double() >= threshold
        probes[kind] = {'gate': gate, 'threshold': threshold, 'cal_accept': cal_accept,
                        'test_accept': test_accept, 'test_probs': test_probs,
                        'cal_positive_accepted': int((cal_accept & labels['cal'].bool()).sum()),
                        'cal_negative_accepted': int((cal_accept & ~labels['cal'].bool()).sum())}
    selected = max(probes, key=lambda key: (probes[key]['cal_positive_accepted'], key))
    winner = probes[selected]
    test_rows = [{**row, 'probability': float(winner['test_probs'][i]),
                  'accepted': bool(winner['test_accept'][i])} for i, row in enumerate(splits['test'])]
    summary = {'selected_feature': selected, 'threshold': winner['threshold'],
               'counts': {key: len(value) for key, value in splits.items()},
               'cal_positive_accepted': winner['cal_positive_accepted'],
               'cal_negative_accepted': winner['cal_negative_accepted'],
               'test_positives': sum(row['label'] for row in test_rows),
               'test_negatives': sum(not row['label'] for row in test_rows),
               'test_true_accepts': sum(row['label'] and row['accepted'] for row in test_rows),
               'test_false_rejects': sum(row['label'] and not row['accepted'] for row in test_rows),
               'test_false_accepts': sum(not row['label'] and row['accepted'] for row in test_rows)}
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    OUT.mkdir()
    gate_path = OUT / 'gate.pt'
    atomic_save({'format': 'spora-research-contrast-intent-v1', 'state': winner['gate'].state_dict(),
                 'threshold': winner['threshold'], 'feature': selected, 'source_sha256': hashes}, gate_path)
    report = {'summary': summary, 'test_rows': test_rows, 'training_examples': splits['train'],
              'calibration_examples': splits['cal'], 'source_sha256': hashes, 'gate_sha256': base.sha(gate_path),
              'candidate_calibration': {key: {'threshold': value['threshold'],
                                               'positive_accepted': value['cal_positive_accepted'],
                                               'negative_accepted': value['cal_negative_accepted']}
                                        for key, value in probes.items()},
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Synthetic templates with disjoint names and question text, not a natural-language benchmark.',
                              'Selection and threshold use the same small calibration split.',
                              'Feature selection does not test entity binding, relation availability, timestamps or memory truth.',
                              'The gate is not integrated into a model or a persistent memory system.']}
    with (OUT / 'result.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
