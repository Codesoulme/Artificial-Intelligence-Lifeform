"""Export and apply manual review for chat regression outputs."""

import argparse
import json
from pathlib import Path


def turn_rows(parent):
    for scenario, rollouts in parent['rollouts'].items():
        for index, row in enumerate(rollouts, 1):
            yield {
                'id': f'{scenario}:{index}',
                'scenario': scenario,
                'turn': index,
                'question': row['question'],
                'answer': row['answer'],
                'automatic_passed': row.get('passed'),
                'required': row.get('required', ()),
                'forbidden': row.get('forbidden', ()),
            }


def export_review(parent_path, output):
    parent = json.loads(parent_path.read_text(encoding='utf-8'))
    rows = list(turn_rows(parent))
    if not rows:
        raise ValueError('Chat regression parent has no turns')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows),
        encoding='utf-8',
    )
    return len(rows)


def apply_review(parent_path, review_path, output):
    parent = json.loads(parent_path.read_text(encoding='utf-8'))
    expected = {row['id'] for row in turn_rows(parent)}
    reviews = {}
    for line_number, line in enumerate(
        review_path.read_text(encoding='utf-8').splitlines(),
        1,
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        event_id = row.get('id')
        if event_id not in expected:
            raise ValueError(f'Unknown review id at line {line_number}: {event_id}')
        if event_id in reviews:
            raise ValueError(f'Duplicate review id: {event_id}')
        if type(row.get('passed')) is not bool:
            raise ValueError(f'Review passed must be boolean: {event_id}')
        if type(row.get('severe_repetition', False)) is not bool:
            raise ValueError(f'Review repetition flag must be boolean: {event_id}')
        reviews[event_id] = row
    missing = expected - set(reviews)
    if missing:
        raise ValueError(f'Manual review is missing {len(missing)} turns')
    passed = sum(review['passed'] for review in reviews.values())
    severe = sum(review.get('severe_repetition', False) for review in reviews.values())
    result = {
        'format': 'spora-manual-language-review-v1',
        'reviewed_turns': len(reviews),
        'passed_turns': passed,
        'severe_repetition_rate': severe / len(reviews),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('export')
    export.add_argument('parent', type=Path)
    export.add_argument('output', type=Path)
    apply = commands.add_parser('apply')
    apply.add_argument('parent', type=Path)
    apply.add_argument('review', type=Path)
    apply.add_argument('output', type=Path)
    options = parser.parse_args()
    if options.command == 'export':
        if options.output.exists():
            raise FileExistsError('Preserve the previous review queue')
        print(json.dumps({
            'turns': export_review(options.parent, options.output),
            'output': str(options.output),
        }, ensure_ascii=False), flush=True)
    else:
        if options.output.exists():
            raise FileExistsError('Preserve the previous manual review result')
        print(json.dumps(
            apply_review(options.parent, options.review, options.output),
            ensure_ascii=False,
        ), flush=True)
