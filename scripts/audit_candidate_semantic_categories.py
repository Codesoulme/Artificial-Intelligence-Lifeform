"""Aggregate semantic cross-validation rows by reviewed question category."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def aggregate(cross_validation, categories):
    if not isinstance(categories, dict):
        raise ValueError('Category map must be an object')
    groups = defaultdict(lambda: {'events': 0, 'correct': 0, 'rows': []})
    for report in cross_validation.get('reports', []):
        for row in report.get('rows', []):
            experience_id = row.get('experience_id')
            category = categories.get(experience_id)
            if not isinstance(category, str) or not category:
                raise ValueError(f'Missing category for {experience_id}')
            bucket = groups[category]
            bucket['events'] += 1
            bucket['correct'] += bool(row.get('passed'))
            bucket['rows'].append(row)
    output = {}
    for category in sorted(groups):
        bucket = groups[category]
        output[category] = {
            'events': bucket['events'],
            'correct': bucket['correct'],
            'accuracy': bucket['correct'] / bucket['events'],
            'rows': bucket['rows'],
        }
    return output


def run(args):
    cross = json.loads(args.cross_validation.read_text(encoding='utf-8'))
    review = json.loads(args.review.read_text(encoding='utf-8'))
    result = {
        'format': 'spora-candidate-semantic-category-audit-v1',
        'cross_validation': str(args.cross_validation),
        'review': str(args.review),
        'categories': aggregate(
            cross['cross_validation'],
            review['categories'],
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        category: {
            'events': row['events'],
            'accuracy': row['accuracy'],
        }
        for category, row in result['categories'].items()
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--cross-validation',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-candidate-semantic-prototype-review-cv5-v1.json'
        ),
    )
    parser.add_argument(
        '--review',
        type=Path,
        default=ROOT / 'data/spora-candidate-review-v1-20261213.json',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-candidate-semantic-category-audit-v1.json'
        ),
    )
    run(parser.parse_args())
