"""Build a publish gate from chat regression and human review evidence."""

import argparse
import json
from pathlib import Path


MIN_CASES = 60
MIN_TURNS = 300
MIN_CHECKED_ACCURACY = .9
MAX_TRUNCATION_RATE = .01
MIN_MANUAL_PASS_RATE = .9
MAX_SEVERE_REPETITION_RATE = .05


def build_gate(result, dataset, manual_review=None, *, arm='parent'):
    scenarios = dataset.get('scenarios', [])
    expected_cases = len(scenarios)
    expected_turns = sum(len(row.get('turns', ())) for row in scenarios)
    summary = result.get('summary', {}).get(arm)
    if not isinstance(summary, dict):
        raise ValueError(f'Chat regression result has no {arm} arm')
    turns = summary.get('turns', 0)
    checked_turns = summary.get('checked_turns', 0)
    checked_passed = summary.get('checked_passed', 0)
    truncated = summary.get('truncated', 0)
    checked_accuracy = (
        checked_passed / checked_turns
        if checked_turns else 0.
    )
    truncation_rate = truncated / max(1, turns)
    automatic_passed = (
        expected_cases >= MIN_CASES
        and expected_turns >= MIN_TURNS
        and summary.get('scenarios') == expected_cases
        and turns == expected_turns
        and checked_turns == turns
        and checked_accuracy >= MIN_CHECKED_ACCURACY
        and truncation_rate <= MAX_TRUNCATION_RATE
    )
    manual_passed = False
    manual = {
        'provided': manual_review is not None,
        'reviewed_turns': None,
        'passed_turns': None,
        'severe_repetition_rate': None,
    }
    if manual_review is not None:
        reviewed = manual_review.get('reviewed_turns')
        passed = manual_review.get('passed_turns')
        repetition = manual_review.get('severe_repetition_rate')
        manual.update({
            'reviewed_turns': reviewed,
            'passed_turns': passed,
            'severe_repetition_rate': repetition,
        })
        manual_passed = (
            type(reviewed) is int
            and reviewed == expected_turns
            and type(passed) is int
            and passed / max(1, reviewed) >= MIN_MANUAL_PASS_RATE
            and isinstance(repetition, (int, float))
            and 0 <= repetition <= MAX_SEVERE_REPETITION_RATE
        )
    gate = {
        'format': 'spora-language-gate-v1',
        'arm': arm,
        'cases': expected_cases,
        'turns': expected_turns,
        'summary': summary,
        'automatic': {
            'passed': automatic_passed,
            'checked_accuracy': checked_accuracy,
            'checked_coverage': checked_turns / max(1, turns),
            'truncation_rate': truncation_rate,
            'minimum_cases': MIN_CASES,
            'minimum_turns': MIN_TURNS,
            'minimum_checked_accuracy': MIN_CHECKED_ACCURACY,
            'maximum_truncation_rate': MAX_TRUNCATION_RATE,
        },
        'manual': manual,
        'passed': automatic_passed and manual_passed,
    }
    return gate


def main(args):
    result = json.loads(args.result.read_text(encoding='utf-8'))
    dataset = json.loads(args.dataset.read_text(encoding='utf-8'))
    manual = (
        json.loads(args.manual_review.read_text(encoding='utf-8'))
        if args.manual_review is not None
        else None
    )
    gate = build_gate(result, dataset, manual, arm=args.arm)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(gate, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'output': str(args.output),
        'passed': gate['passed'],
        'cases': gate['cases'],
        'turns': gate['turns'],
    }, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--manual-review', type=Path)
    parser.add_argument('--arm', default='parent')
    options = parser.parse_args()
    main(options)
