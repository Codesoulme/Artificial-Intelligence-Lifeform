"""Train a pairwise candidate ranker from explicit candidate choices."""

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spora.candidate_preference import (
    choice_accuracy,
    preference_pairs,
    pairwise_accuracy,
    split_pairs,
    train_preference_ranker,
)


def load_events(path):
    path = Path(path)
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]


def run(args):
    train_events = load_events(args.train_journal or args.journal)
    dev_events = (
        load_events(args.dev_journal)
        if args.dev_journal is not None
        else []
    )
    train_pairs = preference_pairs(train_events)
    if args.dev_journal is not None:
        dev_pairs = preference_pairs(dev_events)
    else:
        train_pairs, dev_pairs = split_pairs(
            train_pairs,
            dev_fraction=args.dev_fraction,
        )
    events = train_events + dev_events
    all_pairs = train_pairs + dev_pairs
    material_train = [pair for pair in train_pairs if pair.get('material')]
    material_dev = [pair for pair in dev_pairs if pair.get('material')]
    consensus_train = [
        pair for pair in material_train
        if pair.get('rubric_prefers_chosen') is True
    ]
    consensus_dev = [
        pair for pair in material_dev
        if pair.get('rubric_prefers_chosen') is True
    ]
    if args.material_only:
        train_pairs = material_train
        dev_pairs = material_dev
    if args.consensus_only:
        train_pairs = consensus_train
        dev_pairs = material_dev
    pairs = train_pairs + dev_pairs
    if args.report_only:
        args.output.mkdir(parents=True, exist_ok=True)
        result = {
            'format': 'spora-candidate-preference-data-audit-v1',
            'journal': str(args.journal),
            'train_journal': str(args.train_journal or args.journal),
            'dev_journal': (
                None
                if args.dev_journal is None
                else str(args.dev_journal)
            ),
            'events': len(events),
            'pairs': len(pairs),
            'all_pairs': len(all_pairs),
            'train_pairs': len(train_pairs),
            'dev_pairs': len(dev_pairs),
            'material_train_pairs': len(material_train),
            'material_dev_pairs': len(material_dev),
            'consensus_train_pairs': len(consensus_train),
            'consensus_dev_pairs': len(consensus_dev),
            'material_only': args.material_only,
            'consensus_only': args.consensus_only,
            'min_train_pairs': args.min_train_pairs,
            'min_dev_pairs': args.min_dev_pairs,
            'ready': (
                len(train_pairs) >= args.min_train_pairs
                and len(dev_pairs) >= args.min_dev_pairs
            ),
        }
        (args.output / 'data-audit.json').write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        print(json.dumps(result, ensure_ascii=False))
        return
    if len(train_pairs) < args.min_train_pairs:
        raise ValueError(
            f'Need at least {args.min_train_pairs} training pairs; '
            f'found {len(train_pairs)}'
        )
    if len(dev_pairs) < args.min_dev_pairs:
        raise ValueError(
            f'Need at least {args.min_dev_pairs} development pairs; '
            f'found {len(dev_pairs)}'
        )
    model, train_accuracy = train_preference_ranker(
        train_pairs,
        dimensions=args.dimensions,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        l2=args.l2,
        seed=args.seed,
    )
    dev_accuracy = pairwise_accuracy(model, dev_pairs)
    dev_choices = choice_accuracy(model, dev_events)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save(args.output / 'ranker.pt')
    result = {
        'format': 'spora-candidate-preference-training-v1',
        'train_journal': str(args.train_journal or args.journal),
        'dev_journal': (
            None
            if args.dev_journal is None
            else str(args.dev_journal)
        ),
        'events': len(events),
        'pairs': len(pairs),
        'all_pairs': len(all_pairs),
        'train_pairs': len(train_pairs),
        'dev_pairs': len(dev_pairs),
        'material_train_pairs': len(material_train),
        'material_dev_pairs': len(material_dev),
        'consensus_train_pairs': len(consensus_train),
        'consensus_dev_pairs': len(consensus_dev),
        'material_only': args.material_only,
        'consensus_only': args.consensus_only,
        'dimensions': args.dimensions,
        'epochs': args.epochs,
        'train_pairwise_accuracy': train_accuracy,
        'dev_pairwise_accuracy': dev_accuracy,
        'dev_choice_accuracy': dev_choices['accuracy'],
        'dev_choice_events': dev_choices['events'],
        'dev_choice_rows': dev_choices['rows'],
    }
    (args.output / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--journal',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-candidate-choice-journal-v1.jsonl'
        ),
    )
    parser.add_argument('--train-journal', type=Path)
    parser.add_argument('--dev-journal', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dimensions', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=240)
    parser.add_argument('--learning-rate', type=float, default=0.08)
    parser.add_argument('--l2', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=71395)
    parser.add_argument('--dev-fraction', type=float, default=0.2)
    parser.add_argument('--min-train-pairs', type=int, default=20)
    parser.add_argument('--min-dev-pairs', type=int, default=5)
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--material-only', action='store_true')
    parser.add_argument('--consensus-only', action='store_true')
    options = parser.parse_args()
    if (
        options.dimensions < 16
        or options.epochs < 1
        or options.learning_rate <= 0
        or options.l2 < 0
        or not 0 < options.dev_fraction < 1
        or options.min_train_pairs < 1
        or options.min_dev_pairs < 1
    ):
        parser.error('Preference training settings are invalid')
    run(options)
