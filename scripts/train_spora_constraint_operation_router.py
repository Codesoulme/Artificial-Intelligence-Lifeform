"""Train the frozen-embedding constraint-edit operation router."""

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
from spora.research_constraint_operation_router import (
    LABELS,
    ConstraintOperationModel,
    ConstraintOperationRouter,
    operation_exemplar_probabilities,
    save_constraint_operation_router,
)


SEED = 73019


def metrics(probabilities, rows, thresholds, margins):
    misses = []
    general_false = 0
    for index, row in enumerate(rows):
        values, indices = probabilities[index].topk(2)
        label_index = int(indices[0])
        active = (
            label_index != 0
            and float(values[0]) >= thresholds[label_index]
            and float(values[0] - values[1]) >= margins[label_index]
        )
        predicted = LABELS[label_index] if active else 'general'
        general_false += row['label'] == 'general' and predicted != 'general'
        if predicted != row['label']:
            misses.append({
                'text': row['text'],
                'expected': row['label'],
                'predicted': predicted,
            })
    return {
        'passed': len(rows) - len(misses),
        'total': len(rows),
        'general_false': general_false,
        'misses': misses,
    }


def calibrate(probabilities, rows, max_general_false=1):
    best = None
    for threshold_step in range(30, 96, 5):
        for margin_step in range(0, 61, 5):
            threshold, margin = threshold_step / 100, margin_step / 100
            result = metrics(
                probabilities,
                rows,
                (threshold,) * len(LABELS),
                (margin,) * len(LABELS),
            )
            if result['general_false'] > max_general_false:
                continue
            key = (result['passed'], -result['general_false'], -threshold, -margin)
            if best is None or key > best[0]:
                best = (key, threshold, margin, result)
    if best is None:
        raise ValueError('No valid operation-router calibration point')
    _, threshold, margin, result = best
    return (threshold,) * len(LABELS), (margin,) * len(LABELS), result


def main(args):
    started = perf_counter()
    payload = json.loads(args.data.read_text(encoding='utf-8'))
    train_rows = payload['train']
    calibration_rows = payload['calibration']
    test_rows = payload['test']
    random.Random(SEED).shuffle(train_rows)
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

    train_x = features(train_rows)
    calibration_x = features(calibration_rows)
    test_x = features(test_rows)
    train_y = torch.tensor([LABELS.index(row['label']) for row in train_rows], device=train_x.device)
    counts = Counter(row['label'] for row in train_rows)
    weights = torch.tensor(
        [len(train_y) / (len(LABELS) * counts[label]) for label in LABELS],
        device=train_x.device,
    )
    model = ConstraintOperationModel(train_x.shape[1]).to(train_x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.01)
    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(train_x), train_y, weight=weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    model.eval().requires_grad_(False)

    def probabilities(values):
        with torch.no_grad():
            linear = model(values).softmax(-1).cpu()
            exemplars = operation_exemplar_probabilities(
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
    thresholds, margins, calibration = calibrate(calibration_probabilities, calibration_rows)
    test_result = metrics(probabilities(test_x), test_rows, thresholds, margins)
    args.output.mkdir(parents=True, exist_ok=False)
    router_path = args.output / 'router.pt'
    save_constraint_operation_router(
        router_path,
        model,
        thresholds=thresholds,
        margins=margins,
        embedding_sha256=digest(MODEL / 'model.safetensors'),
        exemplar_features=train_x.cpu(),
        exemplar_labels=train_y.cpu(),
        exemplar_weight=args.exemplar_weight,
        exemplar_k=args.exemplar_k,
        exemplar_temperature=args.exemplar_temperature,
        feature_bins=args.feature_bins,
    )
    report = {
        'format': 'spora-constraint-operation-training-v1',
        'counts': {
            'train': len(train_rows),
            'calibration': len(calibration_rows),
            'test': len(test_rows),
        },
        'thresholds': thresholds,
        'margins': margins,
        'calibration': calibration,
        'test': test_result,
        'router_sha256': digest(router_path),
        'seconds': perf_counter() - started,
    }
    (args.output / 'result.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'counts': report['counts'],
        'calibration': {
            'passed': calibration['passed'],
            'total': calibration['total'],
            'general_false': calibration['general_false'],
        },
        'test': {
            'passed': test_result['passed'],
            'total': test_result['total'],
            'general_false': test_result['general_false'],
        },
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=800)
    parser.add_argument('--learning-rate', type=float, default=.01)
    parser.add_argument('--feature-bins', type=int, default=256)
    parser.add_argument('--exemplar-weight', type=float, default=.5)
    parser.add_argument('--exemplar-k', type=int, default=3)
    parser.add_argument('--exemplar-temperature', type=float, default=.05)
    args = parser.parse_args()
    main(args)
