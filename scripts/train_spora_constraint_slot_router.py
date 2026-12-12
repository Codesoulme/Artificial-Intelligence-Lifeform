"""Train factorized action and family routers on constraint-edit paraphrases."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn import functional as F

from scripts.audit_spora_layer24_opening_window import MODEL, AutoTokenizer, digest, load_full_streamed
from spora.research_behavior_router import blend_probabilities, router_features
from spora.research_constraint_slot_router import (
    ACTION_LABELS,
    FAMILY_LABELS,
    SlotModel,
    reconcile_action,
    reconcile_family,
    split_operation_label,
)


SEED = 81127


def general_false(probabilities, rows, thresholds, margins):
    false = 0
    for index, row in enumerate(rows):
        values, indices = probabilities[index].topk(2)
        target_index = int(indices[0])
        active = (
            target_index != 0
            and float(values[0]) >= thresholds[target_index]
            and float(values[0] - values[1]) >= margins[target_index]
        )
        false += row['label'] == 'general' and active
    return false


def calibrate(probabilities, rows):
    best = None
    for threshold_step in range(25, 96, 5):
        for margin_step in range(0, 66, 5):
            threshold, margin = threshold_step / 100, margin_step / 100
            thresholds = (threshold,) * probabilities.shape[1]
            margins = (margin,) * probabilities.shape[1]
            false = general_false(probabilities, rows, thresholds, margins)
            key = (-false, -threshold, -margin)
            if best is None or key > best[0]:
                best = (key, thresholds, margins, false)
    return best[1], best[2], best[3]


def classify(probabilities, rows, labels, thresholds, margins, label_key):
    misses = []
    correct = 0
    raw_correct = 0
    for index, row in enumerate(rows):
        expected = row[label_key]
        values, indices = probabilities[index].topk(2)
        target_index = int(indices[0])
        active = (
            target_index != 0
            and float(values[0]) >= thresholds[target_index]
            and float(values[0] - values[1]) >= margins[target_index]
        )
        raw_predicted = labels[target_index] if active else 'general'
        predicted = (
            reconcile_action(row['text'], raw_predicted)
            if label_key == 'action_label'
            else reconcile_family(row['text'], raw_predicted)
        )
        raw_correct += raw_predicted == expected
        if predicted == expected:
            correct += 1
        else:
            misses.append({
                'text': row['text'],
                'expected': expected,
                'predicted': predicted,
            })
    return {
        'passed': correct,
        'raw_passed': raw_correct,
        'total': len(rows),
        'misses': misses,
    }


def train_slot(train_x, train_labels, labels, steps, learning_rate):
    counts = Counter(train_labels)
    target = torch.tensor([labels.index(label) for label in train_labels], device=train_x.device)
    weights = torch.tensor(
        [len(target) / (len(labels) * counts[label]) for label in labels],
        device=train_x.device,
    )
    model = SlotModel(train_x.shape[1], labels).to(train_x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.01)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(train_x), target, weight=weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    model.eval().requires_grad_(False)
    return model, target


def probabilities(model, values, train_x, train_target):
    with torch.no_grad():
        linear = model(values).softmax(-1).cpu()
        similarities = values.float().cpu() @ train_x.float().cpu().T
        sim_values, indices = similarities.topk(3, dim=-1)
        exemplar_labels = train_target.cpu()[indices]
        scores = torch.zeros_like(linear)
        weights = torch.exp((sim_values - sim_values.max(dim=-1, keepdim=True).values) / .05)
        for row in range(scores.shape[0]):
            scores[row].scatter_add_(0, exemplar_labels[row], weights[row])
        exemplars = scores / scores.sum(dim=-1, keepdim=True)
        return blend_probabilities(linear, exemplars, exemplar_weight=.5)


def main(args):
    started = perf_counter()
    payload = json.loads(args.data.read_text(encoding='utf-8'))
    for split in ('train', 'calibration', 'test'):
        for row in payload[split]:
            action, family = split_operation_label(row['label'])
            row['action_label'] = action
            row['family_label'] = family
    random.Random(SEED).shuffle(payload['train'])
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    embedding = base.get_input_embeddings().weight.detach()

    def features(rows):
        return torch.stack([
            router_features(embedding, tokenizer, row['text'], bins=args.feature_bins)
            for row in rows
        ])

    train_x = features(payload['train'])
    calibration_x = features(payload['calibration'])
    test_x = features(payload['test'])
    action_model, action_target = train_slot(
        train_x,
        [row['action_label'] for row in payload['train']],
        ACTION_LABELS,
        args.steps,
        args.learning_rate,
    )
    family_model, family_target = train_slot(
        train_x,
        [row['family_label'] for row in payload['train']],
        FAMILY_LABELS,
        args.steps,
        args.learning_rate,
    )
    cal_action = probabilities(action_model, calibration_x, train_x, action_target)
    cal_family = probabilities(family_model, calibration_x, train_x, family_target)
    action_thresholds, action_margins, action_false = calibrate(cal_action, payload['calibration'])
    family_thresholds, family_margins, family_false = calibrate(cal_family, payload['calibration'])
    test_action = classify(
        probabilities(action_model, test_x, train_x, action_target),
        payload['test'], ACTION_LABELS, action_thresholds, action_margins, 'action_label',
    )
    test_family = classify(
        probabilities(family_model, test_x, train_x, family_target),
        payload['test'], FAMILY_LABELS, family_thresholds, family_margins, 'family_label',
    )
    args.output.mkdir(parents=True, exist_ok=False)
    action_path = args.output / 'action.pt'
    family_path = args.output / 'family.pt'
    from spora.research_constraint_slot_router import save_slot_router
    common = {
        'embedding_sha256': digest(MODEL / 'model.safetensors'),
        'exemplar_features': train_x.cpu(),
        'exemplar_weight': .5,
        'exemplar_k': 3,
        'exemplar_temperature': .05,
        'feature_bins': args.feature_bins,
    }
    save_slot_router(
        action_path, action_model, ACTION_LABELS,
        thresholds=action_thresholds, margins=action_margins,
        exemplar_labels=action_target.cpu(), **common,
    )
    save_slot_router(
        family_path, family_model, FAMILY_LABELS,
        thresholds=family_thresholds, margins=family_margins,
        exemplar_labels=family_target.cpu(), **common,
    )
    report = {
        'format': 'spora-constraint-slot-router-training-v1',
        'counts': {name: len(payload[name]) for name in ('train', 'calibration', 'test')},
        'action': {
            'thresholds': action_thresholds,
            'margins': action_margins,
            'calibration_general_false': action_false,
            'test': test_action,
        },
        'family': {
            'thresholds': family_thresholds,
            'margins': family_margins,
            'calibration_general_false': family_false,
            'test': test_family,
        },
        'seconds': perf_counter() - started,
    }
    (args.output / 'result.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'action': {'passed': test_action['passed'], 'total': test_action['total']},
        'family': {'passed': test_family['passed'], 'total': test_family['total']},
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=800)
    parser.add_argument('--learning-rate', type=float, default=.01)
    parser.add_argument('--feature-bins', type=int, default=512)
    args = parser.parse_args()
    main(args)
