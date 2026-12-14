"""Train a small intent gate over frozen features; audit a dense selector.

This is an experimental offline probe with synthetic templates, not a
production router or a claim of reliable general Chinese understanding.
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
from scripts.deepseek_spora_dense_route_diagnostic import NEW_QUERIES, NEW_RECORDS
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from spora.language_training import atomic_save

OUT = ROOT / 'runs/deepseek-spora-route-intent-probe-20261116'
ROUTE_REPORT = ROOT / 'runs/deepseek-spora-dense-route-diagnostic-20261116.json'
TRAIN_NAMES = ('小林', '阿宁', '小赵', '小郑', '小薇', '阿澈', '小芮', '阿禾')
CAL_NAMES = ('小敏', '阿舟', '小乐')
TRAIN_POS = ('{n}喜欢喝什么饮料？', '{n}住在哪里？', '请查询{n}喜欢什么水果。',
             '告诉我{n}的居住城市。', '我想知道{n}的饮品偏好。', '{n}当前爱喝什么？')
TRAIN_NEG = ('不要查{n}的饮料记录。', '别告诉我{n}住在哪里。', '暂停查询{n}的喜好。',
             '给{n}写一句鼓励的话。', '把{n}的饮料改成牛奶。',
             '请分别查询{n}和阿宁的住址。', '如果{n}来访应该如何接待？')
CAL_POS = ('请说出{n}喜欢的饮料。', '{n}目前居住在哪儿？', '我想了解{n}最爱的水果。')
CAL_NEG = ('不需要查询{n}喝什么。', '不要告诉我{n}的地址。',
           '给{name}和{name2}讲个故事。', '把{name}的住址换一下。')
SEED = 89317


def examples(names, positives, negatives):
    rows = []
    for i, name in enumerate(names):
        other = names[(i + 1) % len(names)]
        rows.extend({'text': template.format(n=name, name=name, name2=other), 'intent': True}
                    for template in positives)
        rows.extend({'text': template.format(n=name, name=name, name2=other), 'intent': False}
                    for template in negatives)
    if len({row['text'] for row in rows}) != len(rows):
        raise ValueError('Duplicate examples')
    return rows


def zero_false_accept_threshold(negative_probs):
    if not negative_probs or any(not math.isfinite(value) or not 0 <= value <= 1 for value in negative_probs):
        raise ValueError('Expected finite probability negatives')
    return math.nextafter(max(negative_probs), math.inf)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    start = time.perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt', 'route_report': ROUTE_REPORT}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    prior = json.loads(ROUTE_REPORT.read_text(encoding='utf-8'))
    if hashes['base'] != base.WEIGHT_SHA or any(prior['source_sha256'][key] != hashes[key] for key in ('base', 'layer6', 'layer12')):
        raise ValueError('Feature source mismatch')
    route_threshold = prior['results']['early_mean']['optimistic_same_cases_gate']['threshold']
    train = examples(TRAIN_NAMES, TRAIN_POS, TRAIN_NEG)
    calibration = examples(CAL_NAMES, CAL_POS, CAL_NEG)
    test = [{'text': question, 'expected': expected, 'intent': i < 12}
            for i, (question, expected) in enumerate(NEW_QUERIES)]
    text_sets = [{row['text'] for row in split} for split in (train, calibration, test)]
    if any(text_sets[i] & text_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError('Example split overlap')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    model.requires_grad_(False)
    texts = [text for _, text in NEW_RECORDS] + [row['text'] for split in (train, calibration, test) for row in split]
    early, final = [], []
    with torch.inference_mode():
        for start_index in range(0, len(texts), 8):
            batch = tokenizer(texts[start_index:start_index + 8], padding=True, return_tensors='pt',
                              add_special_tokens=False).to('cuda')
            result = model.model(**batch, output_hidden_states=True, use_cache=False, return_dict=True)
            mask = batch['attention_mask'].unsqueeze(-1)
            early.append(((result.hidden_states[1].float() * mask).sum(1) / mask.sum(1)).cpu())
            final.append(((result.last_hidden_state.float() * mask).sum(1) / mask.sum(1)).cpu())
    early, final = torch.cat(early), torch.cat(final)
    n_records, n_train, n_cal = len(NEW_RECORDS), len(train), len(calibration)
    train_x = F.normalize(final[n_records:n_records + n_train], dim=-1)
    cal_x = F.normalize(final[n_records + n_train:n_records + n_train + n_cal], dim=-1)
    test_x = F.normalize(final[n_records + n_train + n_cal:], dim=-1)
    train_y = torch.tensor([row['intent'] for row in train], dtype=torch.float32)
    gate = nn.Linear(train_x.shape[-1], 1)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=0.02, weight_decay=0.001)
    for step in range(800):
        loss = F.binary_cross_entropy_with_logits(gate(train_x).squeeze(-1), train_y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        cal_probs = gate(cal_x).squeeze(-1).sigmoid()
        test_probs = gate(test_x).squeeze(-1).sigmoid()
    threshold = zero_false_accept_threshold([float(cal_probs[i]) for i, row in enumerate(calibration) if not row['intent']])
    vectors = F.normalize(early, dim=-1)
    similarities = vectors[n_records + n_train + n_cal:] @ vectors[:n_records].T
    rows = []
    for i, case in enumerate(test):
        top = int(similarities[i].argmax())
        similarity = float(similarities[i, top])
        probability = float(test_probs[i])
        accepted = probability >= threshold and similarity >= route_threshold
        selected = NEW_RECORDS[top][0]
        rows.append({**case, 'intent_probability': probability, 'route_similarity': similarity,
                     'selected': selected, 'accepted': accepted,
                     'correct_answer_route': accepted and case['expected'] is not None and selected == case['expected']})
    negative_calibration = sum(not row['intent'] for row in calibration)
    positive_calibration = len(calibration) - negative_calibration
    summary = {'train': len(train), 'calibration': len(calibration), 'test': len(test),
               'intent_threshold': threshold, 'route_threshold': route_threshold,
               'calibration_false_accepts': sum(not row['intent'] and float(cal_probs[i]) >= threshold for i, row in enumerate(calibration)),
               'calibration_false_rejects': sum(row['intent'] and float(cal_probs[i]) < threshold for i, row in enumerate(calibration)),
               'calibration_negatives': negative_calibration, 'calibration_positives': positive_calibration,
               'test_known_total': sum(row['expected'] is not None for row in rows),
               'test_correct_routes': sum(row['correct_answer_route'] for row in rows),
               'test_missing_or_nonread_total': sum(row['expected'] is None for row in rows),
               'test_false_accepts': sum(row['expected'] is None and row['accepted'] for row in rows),
               'test_false_rejects': sum(row['expected'] is not None and not row['accepted'] for row in rows),
               'test_wrong_routes': sum(row['expected'] is not None and row['accepted'] and not row['correct_answer_route'] for row in rows)}
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    OUT.mkdir()
    gate_path = OUT / 'gate.pt'
    atomic_save({'format': 'spora-research-route-intent-v1', 'state': gate.state_dict(),
                 'threshold': threshold, 'source_sha256': hashes, 'feature': 'final_mean_l2',
                 'seed': SEED, 'steps': 800}, gate_path)
    result = {'summary': summary, 'rows': rows, 'training_examples': train, 'calibration_examples': calibration,
              'source_sha256': hashes, 'gate_sha256': base.sha(gate_path), 'seconds': time.perf_counter() - start,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Small synthetic templates; no general Chinese intent or safety claim.',
                              'Calibration selects a threshold using 12 negatives; zero calibration errors do not prove safety.',
                              'Test wording and routing thresholds have been inspected in earlier experiments.',
                              'Intent gate cannot establish entity existence, factual truth, temporal order or memory provenance.',
                              'No durable write, conflict handling, generation, or independent deployment evaluation.']}
    with (OUT / 'result.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
