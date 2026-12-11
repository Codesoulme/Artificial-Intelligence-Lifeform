"""Train a frozen-embedding intent router for conditional behavior residuals."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn import functional as F

from scripts.audit_spora_layer24_opening_window import (
    MODEL, AutoTokenizer, digest, load_full_streamed, store_json, torch,
)
from spora.research_behavior_router import (
    BehaviorRouterModel, LABELS, blend_probabilities, exemplar_probabilities,
    route_outputs, router_features, routing_metrics, save_behavior_router,
    select_routing_thresholds,
)


SEED = 34119


def category_label(category):
    return {
        'identity': 'identity',
        'time': 'time_surface',
        'list': 'numbered_list',
        'adverse_plan': 'adverse_plan',
    }.get(category, 'general')


def supplemental_examples(path):
    payload = json.loads(path.read_text(encoding='utf-8'))
    rows = []
    for example in payload['examples']:
        text = example['text']
        label = example['label']
        if label not in LABELS:
            raise ValueError(f'Unknown supplemental router label {label!r}')
        rows.append((text, label))
    return rows


def training_examples(behavior_path, revision_path, supplemental_paths=()):
    behavior = json.loads(behavior_path.read_text(encoding='utf-8'))
    examples = []
    for example in behavior['examples']:
        user = next(
            (message['content'] for message in reversed(example['messages'])
             if message['role'] == 'user'),
            None,
        )
        if user is None:
            raise ValueError('Behavior example has no user message')
        examples.append((user, category_label(example['category'])))
    revision = json.loads(revision_path.read_text(encoding='utf-8'))
    for dialogue in revision['training']:
        for user, _ in dialogue:
            examples.append((user, 'general'))
    for path in supplemental_paths:
        examples.extend(supplemental_examples(path))
    merged = {}
    for text, label in examples:
        previous = merged.get(text)
        if previous is not None and previous != label:
            raise ValueError(f'Conflicting behavior router labels for {text!r}')
        merged[text] = label
    rows = [(text, label) for text, label in merged.items()]
    random.Random(SEED).shuffle(rows)
    return rows


def load_labeled_rows(path):
    payload = json.loads(path.read_text(encoding='utf-8'))
    rows = [(row['text'], row['expected']) for row in payload['examples']]
    if any(label not in LABELS for _, label in rows):
        raise ValueError('Router test has an unknown label')
    return rows


def main(args):
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    train_rows = training_examples(
        args.behavior_data,
        args.revision_data,
        args.supplemental_data,
    )
    calibration_rows = load_labeled_rows(args.calibration_data)
    for path in args.calibration_extra:
        calibration_rows.extend(load_labeled_rows(path))
    test_rows = load_labeled_rows(args.test_data)
    protected = {
        path: digest(path) for path in (
            args.behavior_data, args.revision_data, *args.supplemental_data,
            args.calibration_data, *args.calibration_extra, args.test_data,
            MODEL / 'config.json', MODEL / 'model.safetensors',
            MODEL / 'tokenizer.json', MODEL / 'tokenizer_config.json',
            Path(__file__),
        )
    }
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    embedding = base.get_input_embeddings().weight.detach()
    train_texts = [text for text, _ in train_rows]
    calibration_texts = [text for text, _ in calibration_rows]
    test_texts = [text for text, _ in test_rows]
    train_vectors = torch.stack([
        router_features(embedding, tokenizer, text, bins=args.feature_bins)
        for text in train_texts
    ])
    calibration_vectors = torch.stack([
        router_features(embedding, tokenizer, text, bins=args.feature_bins)
        for text in calibration_texts
    ])
    test_vectors = torch.stack([
        router_features(embedding, tokenizer, text, bins=args.feature_bins)
        for text in test_texts
    ])
    train_labels = torch.tensor(
        [LABELS.index(label) for _, label in train_rows],
        device=train_vectors.device,
    )
    test_labels = [label for _, label in test_rows]
    calibration_labels = [label for _, label in calibration_rows]
    counts = Counter(label for _, label in train_rows)
    weights = torch.tensor(
        [len(train_rows) / (len(LABELS) * counts[label]) for label in LABELS],
        device=train_vectors.device,
    )
    model = BehaviorRouterModel(train_vectors.shape[1]).to(train_vectors.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.01)
    trace = []
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(train_vectors)
        loss = F.cross_entropy(logits, train_labels, weight=weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % 32 == 0:
            trace.append({'step': step + 1, 'loss': float(loss.detach())})
            print(trace[-1], flush=True)
    model.eval().requires_grad_(False)
    with torch.no_grad():
        train_predictions = model(train_vectors).argmax(-1)
    train_correct = int((train_predictions == train_labels).sum())
    train_total = len(train_labels)

    def probabilities(features):
        with torch.no_grad():
            linear = model(features).softmax(-1).cpu()
            exemplars = exemplar_probabilities(
                features.float().cpu(),
                train_vectors.float().cpu(),
                train_labels.cpu(),
                k=args.exemplar_k,
                temperature=args.exemplar_temperature,
            )
            return blend_probabilities(
                linear,
                exemplars,
                exemplar_weight=args.exemplar_weight,
            )

    with torch.no_grad():
        calibration_probabilities = probabilities(calibration_vectors)
        test_probabilities = probabilities(test_vectors)
    thresholds, margins, calibration_metrics = select_routing_thresholds(
        calibration_probabilities,
        calibration_labels,
        max_false_activation=args.max_false_activation,
    )
    test_outputs = route_outputs(
        test_probabilities, thresholds=thresholds, margins=margins,
    )
    test_metrics = routing_metrics(test_outputs, test_labels)
    for metrics, texts in (
        (calibration_metrics, calibration_texts),
        (test_metrics, test_texts),
    ):
        for miss in metrics['misses']:
            miss['text'] = texts[miss['index']]
    route = args.output / 'router.pt'
    save_behavior_router(
        route,
        model,
        threshold=max(thresholds[1:]),
        margin=max(margins[1:]),
        embedding_sha256=protected[MODEL / 'model.safetensors'],
        thresholds=thresholds,
        margins=margins,
        exemplar_features=train_vectors,
        exemplar_labels=train_labels,
        exemplar_weight=args.exemplar_weight,
        exemplar_k=args.exemplar_k,
        exemplar_temperature=args.exemplar_temperature,
        feature_bins=args.feature_bins,
    )
    if any(digest(path) != value for path, value in protected.items()):
        raise ValueError('A behavior router source changed')
    report = {
        'format': 'spora-behavior-router-training-v2',
        'train_rows': len(train_rows),
        'train_counts': dict(counts),
        'train_correct': train_correct,
        'train_total': train_total,
        'thresholds': thresholds,
        'margins': margins,
        'max_false_activation': args.max_false_activation,
        'feature_bins': args.feature_bins,
        'exemplar_weight': args.exemplar_weight,
        'exemplar_k': args.exemplar_k,
        'exemplar_temperature': args.exemplar_temperature,
        'calibration': calibration_metrics,
        'test': test_metrics,
        'trace': trace,
        'sources': {str(path): value for path, value in protected.items()},
        'router_sha256': digest(route),
        'seconds': perf_counter() - started,
        'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
    }
    store_json(args.output / 'result.json', report)
    print({
        'train': f'{train_correct}/{train_total}',
        'calibration': (
            f"{calibration_metrics['passed']}/{calibration_metrics['total']}"
        ),
        'test': f"{test_metrics['passed']}/{test_metrics['total']}",
        'test_false_activation_rate': test_metrics['false_activation_rate'],
        'test_special_recall': test_metrics['special_recall'],
        'thresholds': dict(zip(LABELS, thresholds, strict=True)),
        'margins': dict(zip(LABELS, margins, strict=True)),
    }, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('behavior_data', type=Path)
    parser.add_argument('revision_data', type=Path)
    parser.add_argument('calibration_data', type=Path)
    parser.add_argument('test_data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--supplemental-data', type=Path, action='append', default=[])
    parser.add_argument('--calibration-extra', type=Path, action='append', default=[])
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--learning-rate', type=float, default=.01)
    parser.add_argument('--feature-bins', type=int, default=256)
    parser.add_argument('--exemplar-weight', type=float, default=0.)
    parser.add_argument('--exemplar-k', type=int, default=1)
    parser.add_argument('--exemplar-temperature', type=float, default=.08)
    parser.add_argument('--max-false-activation', type=float, default=.05)
    args = parser.parse_args()
    if (
        args.steps < 1
        or args.learning_rate <= 0
        or args.feature_bins < 0
        or not 0 <= args.exemplar_weight <= 1
        or args.exemplar_k < 1
        or args.exemplar_temperature <= 0
        or not 0 <= args.max_false_activation <= 1
    ):
        parser.error('Router training settings are invalid')
    main(args)
