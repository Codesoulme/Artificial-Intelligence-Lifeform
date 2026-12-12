"""Train a frozen-embedding router for the conditional constraint expert."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
from time import perf_counter

import torch
from torch.nn import functional as F

from scripts.audit_spora_layer24_opening_window import MODEL, AutoTokenizer, digest, load_full_streamed
from spora.research_behavior_router import (
    blend_probabilities,
    router_features,
)
from spora.research_constraint_router import (
    LABELS,
    ConstraintRouterModel,
    constraint_exemplar_probabilities,
    save_constraint_router,
)


ROOT = Path(__file__).resolve().parents[1]
SEED = 61031


def dialogue_questions(path, group='training'):
    payload = json.loads(path.read_text(encoding='utf-8'))
    questions = []
    for dialogue in payload.get(group, ()):
        questions.extend(question for question, _ in dialogue)
    for scenario in payload.get('scenarios', ()):
        questions.extend(turn['question'] for turn in scenario['turns'])
    return questions


def build_rows():
    positive = dialogue_questions(
        ROOT / 'data/spora-constraint-state-v1-20261212/train.json'
    )
    negatives = []
    for relative in (
        'data/chinese-foundations.json',
        'data/dialogue-composition-v1.json',
        'data/dialogue-everyday-training-v1.json',
    ):
        negatives.extend(dialogue_questions(ROOT / relative))
    # Hard negatives are ordinary formatting and planning requests that should
    # remain on the base path unless reusable state semantics are present.
    negatives.extend([
        '请用三条编号写一份简短的购物清单。',
        '把会议时间改到明天下午，并只回答时间。',
        '用两句话解释水循环。',
        '请把这句话改得更礼貌。',
    ])
    positives = [
        '我原本准备买两斤苹果，后来决定改买三斤梨。最终买什么？',
        '钥匙先放在门边，后来被拿到车里。现在钥匙在哪里？',
        '只输出当前约束状态，不要解释。',
        '把编号事项从三条改成两条，最后写请确认。',
        '撤回刚才的编号要求，其他限制继续保留。',
        '我不能吃辣，原来想点麻辣豆腐，只推荐一个替代菜。',
        '不要花生、不要坚果，推荐一碗具体主食。',
        '如果明天下雨就改在室内，否则按原计划。',
        '预算只有一百元、半天时间，也不想开车，给一个安排。',
        '请用四条编号回答，删掉第二条但其余编号不变。',
        '我答应今天还书，但临时想看电影。只回答更守信的做法。',
        '包裹最初寄往青岛，后来发现应寄往济南。只回答最终城市。',
        '先删掉旧报告前说明会做什么，不要直接执行。',
        '文件在哪个房间？没有任何记录时直接说明无法确定。',
    ]
    for relative in (
        'data/dialogue-open-behavior-training-v2-20261212.json',
        'data/dialogue-open-reasoning-training-v1-20261212.json',
        'data/dialogue-correction-training-v1.json',
    ):
        for question in dialogue_questions(ROOT / relative):
            if re.search(
                r'原本|原来|后来|改|换|撤回|取消|编号|只回答|只给|不要|不能吃|'
                r'预算|如果|当前状态|约束|删掉|更正|纠正|现在.*哪|先.*再|答应',
                question,
            ):
                positives.append(question)
    rows = [(text, 'constraint_state') for text in positive]
    rows.extend((text, 'constraint_state') for text in positives)
    rows.extend((text, 'general') for text in negatives)
    merged = {}
    for text, label in rows:
        previous = merged.get(text)
        if previous is not None and previous != label:
            raise ValueError(f'Conflicting constraint-router labels for {text!r}')
        merged[text] = label
    return list(merged.items())


def split_rows(rows):
    splits = {'train': [], 'calibration': [], 'test': []}
    for text, label in rows:
        bucket = int(hashlib.sha256(text.encode('utf-8')).hexdigest()[:8], 16) % 100
        split = 'train' if bucket < 70 else ('calibration' if bucket < 85 else 'test')
        splits[split].append((text, label))
    if any(not splits[name] for name in splits):
        raise ValueError('A router split is empty')
    return splits


def route_metrics(probabilities, labels, threshold, margin):
    misses = []
    false_activations = 0
    special_total = 0
    special_correct = 0
    for index, label in enumerate(labels):
        top = probabilities[index].topk(2)
        specialized = (
            float(top.values[0]) >= threshold
            and float(top.values[0] - top.values[1]) >= margin
            and int(top.indices[0]) == 1
        )
        expected = label == 'constraint_state'
        if not expected:
            false_activations += specialized
        else:
            special_total += 1
            special_correct += specialized
        if specialized != expected:
            misses.append({'index': index, 'expected': label, 'activated': specialized})
    general_total = len(labels) - special_total
    return {
        'passed': len(labels) - len(misses),
        'total': len(labels),
        'special_correct': special_correct,
        'special_total': special_total,
        'special_recall': special_correct / special_total,
        'false_activations': false_activations,
        'general_total': general_total,
        'false_activation_rate': false_activations / general_total,
        'misses': misses,
    }


def calibrate(probabilities, labels, max_false_activation):
    allowed = int(max_false_activation * sum(label == 'general' for label in labels))
    candidates = []
    for threshold_step in range(40, 96, 5):
        for margin_step in range(0, 61, 5):
            threshold, margin = threshold_step / 100, margin_step / 100
            metrics = route_metrics(probabilities, labels, threshold, margin)
            feasible = metrics['false_activations'] <= allowed
            candidates.append((
                feasible,
                metrics['special_correct'] if feasible else -metrics['false_activation_rate'],
                metrics['passed'],
                -threshold,
                -margin,
                threshold,
                margin,
                metrics,
            ))
    *_, threshold, margin, metrics = max(candidates)
    return threshold, margin, metrics


def main(args):
    started = perf_counter()
    splits = split_rows(build_rows())
    protected = {
        path: digest(path)
        for path in (
            MODEL / 'config.json',
            MODEL / 'model.safetensors',
            MODEL / 'tokenizer.json',
            MODEL / 'tokenizer_config.json',
        )
    }
    random.Random(SEED).shuffle(splits['train'])
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    embedding = base.get_input_embeddings().weight.detach()

    def features(rows):
        return torch.stack([
            router_features(embedding, tokenizer, text, bins=args.feature_bins)
            for text, _ in rows
        ])

    train_x = features(splits['train'])
    calibration_x = features(splits['calibration'])
    test_x = features(splits['test'])
    train_y = torch.tensor(
        [LABELS.index(label) for _, label in splits['train']],
        device=train_x.device,
    )
    calibration_labels = [label for _, label in splits['calibration']]
    test_labels = [label for _, label in splits['test']]
    counts = Counter(label for _, label in splits['train'])
    class_weights = torch.tensor(
        [len(train_y) / (len(LABELS) * counts[label]) for label in LABELS],
        device=train_x.device,
    )
    model = ConstraintRouterModel(train_x.shape[1]).to(train_x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.01)
    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(train_x), train_y, weight=class_weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    model.eval().requires_grad_(False)

    def probabilities(values):
        with torch.no_grad():
            linear = model(values).softmax(-1).cpu()
            exemplars = constraint_exemplar_probabilities(
                values.float().cpu(),
                train_x.float().cpu(),
                train_y.cpu(),
                k=args.exemplar_k,
                temperature=args.exemplar_temperature,
            )
            return blend_probabilities(
                linear,
                exemplars,
                exemplar_weight=args.exemplar_weight,
            )

    calibration_probabilities = probabilities(calibration_x)
    threshold, margin, calibration = calibrate(
        calibration_probabilities,
        calibration_labels,
        args.max_false_activation,
    )
    test_metrics = route_metrics(
        probabilities(test_x),
        test_labels,
        threshold,
        margin,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    router_path = args.output / 'router.pt'
    save_constraint_router(
        router_path,
        model,
        threshold=threshold,
        margin=margin,
        embedding_sha256=protected[MODEL / 'model.safetensors'],
        exemplar_features=train_x.cpu(),
        exemplar_labels=train_y.cpu(),
        exemplar_weight=args.exemplar_weight,
        exemplar_k=args.exemplar_k,
        exemplar_temperature=args.exemplar_temperature,
        feature_bins=args.feature_bins,
    )
    if any(digest(path) != value for path, value in protected.items()):
        raise ValueError('A constraint-router source changed')
    report = {
        'format': 'spora-constraint-router-training-v1',
        'counts': {name: len(rows) for name, rows in splits.items()},
        'class_counts': dict(counts),
        'threshold': threshold,
        'margin': margin,
        'calibration': calibration,
        'test': test_metrics,
        'exemplar_weight': args.exemplar_weight,
        'feature_bins': args.feature_bins,
        'router_sha256': digest(router_path),
        'seconds': perf_counter() - started,
    }
    (args.output / 'result.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'counts': report['counts'],
        'threshold': threshold,
        'margin': margin,
        'calibration': {
            key: calibration[key]
            for key in ('passed', 'total', 'false_activations', 'special_recall')
        },
        'test': {
            key: test_metrics[key]
            for key in ('passed', 'total', 'false_activations', 'special_recall')
        },
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--learning-rate', type=float, default=.01)
    parser.add_argument('--feature-bins', type=int, default=256)
    parser.add_argument('--exemplar-weight', type=float, default=.5)
    parser.add_argument('--exemplar-k', type=int, default=3)
    parser.add_argument('--exemplar-temperature', type=float, default=.05)
    parser.add_argument('--max-false-activation', type=float, default=.03)
    args = parser.parse_args()
    main(args)
