"""Train a frozen-feature router for exact state response templates."""

import argparse
from collections import Counter
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn import functional as F

from scripts.audit_spora_layer24_opening_window import (
    MODEL, AutoTokenizer, digest, load_full_streamed, store_json,
)
from spora.research_behavior_router import router_features
from spora.state_template_router import (
    LABELS, StateTemplateRouterModel, load_labelled_examples,
    save_state_template_router,
)


def split_train(rows, seed=37123):
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    calibration_count = max(1, len(shuffled) // 5)
    return shuffled[calibration_count:], shuffled[:calibration_count]


def predict_route(probabilities, threshold, margin):
    values, indices = probabilities.topk(2, dim=-1)
    result = []
    for row in range(probabilities.shape[0]):
        if (
            float(values[row, 0]) < threshold
            or float(values[row, 0] - values[row, 1]) < margin
        ):
            result.append(None)
        else:
            result.append(LABELS[int(indices[row, 0])])
    return result


def choose_threshold(probabilities, expected):
    candidates = []
    for threshold in (value / 100 for value in range(40, 96, 5)):
        for margin in (value / 100 for value in range(0, 51, 5)):
            predicted = predict_route(probabilities, threshold, margin)
            passed = sum(
                actual == target
                for actual, target in zip(predicted, expected, strict=True)
            )
            abstain = sum(actual is None for actual in predicted)
            candidates.append(((passed, -abstain, -threshold), threshold, margin, passed, abstain))
    return max(candidates)


def main(args):
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    train_all = load_labelled_examples(args.train)
    test_rows = load_labelled_examples(args.dev)
    train, calibration = split_train(train_all)
    if not train or not calibration or not test_rows:
        raise ValueError('State-template train/dev data is empty')
    protected = {
        path: digest(path) for path in (
            args.train, args.dev,
            MODEL / 'config.json',
            MODEL / 'model.safetensors',
            MODEL / 'tokenizer.json',
            MODEL / 'tokenizer_config.json',
            Path(__file__),
        )
    }
    torch.manual_seed(37123)
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False,
    )
    base = load_full_streamed(stage_output_projection=True)
    embedding = base.get_input_embeddings().weight.detach()

    def vectors(rows):
        return torch.stack([
            router_features(embedding, tokenizer, text, bins=args.feature_bins)
            for text, _ in rows
        ])

    train_vectors = vectors(train)
    calibration_vectors = vectors(calibration)
    test_vectors = vectors(test_rows)
    train_labels = torch.tensor(
        [LABELS.index(label) for _, label in train],
        device=train_vectors.device,
    )
    model = StateTemplateRouterModel(train_vectors.shape[1]).to(train_vectors.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.01)
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(train_vectors), train_labels)
        loss.backward()
        optimizer.step()
        if (step + 1) % 100 == 0:
            print({'step': step + 1, 'loss': float(loss.detach())}, flush=True)
    model.eval().requires_grad_(False)
    with torch.no_grad():
        calibration_probabilities = model(calibration_vectors).softmax(-1).cpu()
        test_probabilities = model(test_vectors).softmax(-1).cpu()
    _, threshold, margin, calibration_passed, calibration_abstain = choose_threshold(
        calibration_probabilities,
        [label for _, label in calibration],
    )
    predicted = predict_route(test_probabilities, threshold, margin)
    expected = [label for _, label in test_rows]
    passed = sum(
        actual == target
        for actual, target in zip(predicted, expected, strict=True)
    )
    route_path = args.output / 'router.pt'
    save_state_template_router(
        route_path,
        model,
        threshold=threshold,
        margin=margin,
        feature_bins=args.feature_bins,
    )
    if any(digest(path) != value for path, value in protected.items()):
        raise ValueError('A state-template router source changed')
    report = {
        'format': 'spora-state-template-router-training-v1',
        'train_rows': len(train),
        'calibration_rows': len(calibration),
        'test_rows': len(test_rows),
        'threshold': threshold,
        'margin': margin,
        'calibration_passed': calibration_passed,
        'calibration_abstain': calibration_abstain,
        'test_passed': passed,
        'test_abstain': sum(label is None for label in predicted),
        'test_counts': dict(Counter(expected)),
        'sources': {str(path): value for path, value in protected.items()},
        'router_sha256': digest(route_path),
        'seconds': perf_counter() - started,
    }
    store_json(args.output / 'result.json', report)
    print({key: report[key] for key in (
        'train_rows', 'calibration_rows', 'test_rows',
        'threshold', 'margin', 'calibration_passed',
        'test_passed', 'test_abstain',
    )}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train', type=Path)
    parser.add_argument('dev', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--learning-rate', type=float, default=.01)
    parser.add_argument('--feature-bins', type=int, default=256)
    options = parser.parse_args()
    if options.steps < 1 or options.learning_rate <= 0 or options.feature_bins < 0:
        parser.error('Invalid state-template router settings')
    main(options)
