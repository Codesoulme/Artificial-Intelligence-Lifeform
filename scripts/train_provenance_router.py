"""Train a compact provenance-question router with independent negatives."""

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from spora.provenance import is_provenance_question
from spora.provenance_router import (
    ProvenanceQuestionRouter,
    hashed_features,
)


PROVENANCE_TRAIN = ROOT / 'data/spora-provenance-curriculum-train-v2-20261213.json'
PROVENANCE_DEV = ROOT / 'data/spora-provenance-curriculum-dev-v2-20261213.json'
NEGATIVE_TRAIN = (
    ROOT / 'data/spora-grounded-dialogue-train-v1-20261212.json',
    ROOT / 'data/dialogue-open-behavior-training-v2-20261212.json',
    ROOT / 'data/dialogue-open-reasoning-training-v1-20261212.json',
    ROOT / 'data/dialogue-long-history-replay-v1-20261212.json',
)
NEGATIVE_DEV = (
    ROOT / 'data/spora-grounded-dialogue-dev-v1-20261212.json',
    ROOT / 'data/backbone-free-comparison-20261213.json',
)


def collect_questions(value):
    questions = []
    if isinstance(value, dict):
        if (
            value.get('role') == 'user'
            and isinstance(value.get('content'), str)
        ):
            questions.append(value['content'])
        for child in value.values():
            questions.extend(collect_questions(child))
    elif isinstance(value, list):
        if (
            len(value) == 2
            and all(isinstance(part, str) for part in value)
        ):
            questions.append(value[0])
        else:
            for child in value:
                questions.extend(collect_questions(child))
    return questions


def questions_from(path):
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    return list(dict.fromkeys(collect_questions(payload)))


def metrics(probabilities, labels, threshold=0.5):
    predicted = [probability >= threshold for probability in probabilities]
    true_positive = sum(p and y for p, y in zip(predicted, labels))
    false_positive = sum(p and not y for p, y in zip(predicted, labels))
    false_negative = sum(not p and y for p, y in zip(predicted, labels))
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        'rows': len(labels),
        'true_positive': true_positive,
        'false_positive': false_positive,
        'false_negative': false_negative,
        'precision': precision,
        'recall': recall,
        'f1': f1,
    }


def run(args):
    positive_train = questions_from(PROVENANCE_TRAIN)
    positive_dev = questions_from(PROVENANCE_DEV)
    negative_train = [
        question
        for path in NEGATIVE_TRAIN
        for question in questions_from(path)
    ]
    negative_dev = [
        question
        for path in NEGATIVE_DEV
        for question in questions_from(path)
    ]
    positive_train = list(dict.fromkeys(positive_train))
    negative_train = list(dict.fromkeys(negative_train))
    positive_dev = list(dict.fromkeys(positive_dev))
    negative_dev = list(dict.fromkeys(negative_dev))
    train_questions = positive_train + negative_train
    train_labels = torch.tensor(
        [1.0] * len(positive_train) + [0.0] * len(negative_train)
    )
    features = torch.stack([
        hashed_features(question, args.dimensions)
        for question in train_questions
    ])
    weight = torch.zeros(args.dimensions, requires_grad=True)
    bias = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.Adam([weight, bias], lr=args.lr)
    positive_weight = torch.tensor(
        len(negative_train) / max(1, len(positive_train))
    )
    for _ in range(args.steps):
        logits = features @ weight + bias
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits,
            train_labels,
            pos_weight=positive_weight,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    router = ProvenanceQuestionRouter(
        weight,
        bias,
        args.dimensions,
        args.threshold,
    )
    dev_questions = positive_dev + negative_dev
    dev_labels = [1] * len(positive_dev) + [0] * len(negative_dev)
    learned_probabilities = [
        router.probability(question)
        for question in dev_questions
    ]
    keyword_probabilities = [
        float(is_provenance_question(question))
        for question in dev_questions
    ]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    router.save(output / 'router.json')
    result = {
        'format': 'spora-provenance-router-training-v1',
        'train': {
            'positive': len(positive_train),
            'negative': len(negative_train),
            'steps': args.steps,
            'dimensions': args.dimensions,
            'lr': args.lr,
            'threshold': args.threshold,
        },
        'dev': {
            'positive': len(positive_dev),
            'negative': len(negative_dev),
            'learned': metrics(learned_probabilities, dev_labels, args.threshold),
            'keyword': metrics(keyword_probabilities, dev_labels, 0.5),
        },
        'positive_dev': positive_dev,
        'negative_dev': negative_dev,
    }
    (output / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(result['dev'], ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dimensions', type=int, default=1024)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--lr', type=float, default=0.05)
    parser.add_argument('--threshold', type=float, default=0.5)
    options = parser.parse_args()
    if (
        options.dimensions < 8
        or options.steps < 1
        or not 0 < options.lr <= 1
        or not 0 < options.threshold < 1
    ):
        parser.error('Router settings are invalid')
    run(options)
