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
    BehaviorRouterModel, LABELS, router_features, save_behavior_router,
)


SEED = 34119


def category_label(category):
    return {
        'identity': 'identity',
        'time': 'time_surface',
        'list': 'numbered_list',
        'adverse_plan': 'adverse_plan',
    }.get(category, 'general')


def training_examples(behavior_path, revision_path):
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
    merged = {}
    for text, label in examples:
        previous = merged.get(text)
        if previous is not None and previous != label:
            raise ValueError(f'Conflicting behavior router labels for {text!r}')
        merged[text] = label
    rows = [(text, label) for text, label in merged.items()]
    random.Random(SEED).shuffle(rows)
    return rows


def load_test(path):
    payload = json.loads(path.read_text(encoding='utf-8'))
    rows = [(row['text'], row['expected']) for row in payload['examples']]
    if any(label not in LABELS for _, label in rows):
        raise ValueError('Router test has an unknown label')
    return rows


def route_accuracy(probabilities, expected, *, threshold, margin):
    top = probabilities.topk(2, dim=-1)
    values, indices = top.values, top.indices
    correct = 0
    for index, label in enumerate(expected):
        routed = None
        if float(values[index, 0]) >= threshold and float(values[index, 0] - values[index, 1]) >= margin:
            routed = LABELS[int(indices[index, 0])]
            if routed == 'general':
                routed = None
        target = None if label == 'general' else label
        correct += routed == target
    return correct


def main(args):
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    train_rows = training_examples(args.behavior_data, args.revision_data)
    test_rows = load_test(args.test_data)
    protected = {
        path: digest(path) for path in (
            args.behavior_data, args.revision_data, args.test_data,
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
    test_texts = [text for text, _ in test_rows]
    train_vectors = torch.stack([
        router_features(embedding, tokenizer, text, bins=256) for text in train_texts
    ])
    test_vectors = torch.stack([
        router_features(embedding, tokenizer, text, bins=256) for text in test_texts
    ])
    train_labels = torch.tensor(
        [LABELS.index(label) for _, label in train_rows],
        device=train_vectors.device,
    )
    test_labels = [label for _, label in test_rows]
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
    with torch.no_grad():
        test_probabilities = model(test_vectors).softmax(-1).cpu()
    best = None
    for threshold in [x / 100 for x in range(35, 96, 5)]:
        for margin in [x / 100 for x in range(0, 51, 5)]:
            correct = route_accuracy(
                test_probabilities, test_labels,
                threshold=threshold, margin=margin,
            )
            candidate = (correct, threshold, margin)
            if best is None or candidate > best:
                best = candidate
    test_correct, threshold, margin = best
    route = args.output / 'router.pt'
    save_behavior_router(
        route,
        model,
        threshold=threshold,
        margin=margin,
        embedding_sha256=protected[MODEL / 'model.safetensors'],
        feature_bins=256,
    )
    if any(digest(path) != value for path, value in protected.items()):
        raise ValueError('A behavior router source changed')
    report = {
        'format': 'spora-behavior-router-training-v1',
        'train_rows': len(train_rows),
        'train_counts': dict(counts),
        'train_correct': train_correct,
        'train_total': train_total,
        'test_correct': test_correct,
        'test_total': len(test_rows),
        'threshold': threshold,
        'margin': margin,
        'trace': trace,
        'sources': {str(path): value for path, value in protected.items()},
        'router_sha256': digest(route),
        'seconds': perf_counter() - started,
        'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
    }
    store_json(args.output / 'result.json', report)
    print({
        'train': f'{train_correct}/{train_total}',
        'test': f'{test_correct}/{len(test_rows)}',
        'threshold': threshold,
        'margin': margin,
    }, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('behavior_data', type=Path)
    parser.add_argument('revision_data', type=Path)
    parser.add_argument('test_data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--learning-rate', type=float, default=.01)
    args = parser.parse_args()
    if args.steps < 1 or args.learning_rate <= 0:
        parser.error('Router training settings are invalid')
    main(args)
