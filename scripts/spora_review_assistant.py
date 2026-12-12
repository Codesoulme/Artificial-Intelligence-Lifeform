"""Flag chat outputs that need closer human review without approving them."""

import argparse
import json
from pathlib import Path
import re

from spora.conversation_metrics import repetition_metrics


def assess_review_row(row):
    answer = str(row.get('answer', ''))
    reasons = []
    if not answer.strip():
        reasons.append('empty_answer')
    metrics = repetition_metrics(answer)
    if (
        metrics['obvious_loop']
        or metrics['repeated_4gram_fraction'] >= .6
        or re.search(r"(.)\1{5,}", answer)
    ):
        reasons.append('obvious_repetition')
    if not row.get('automatic_passed', False):
        reasons.append('automatic_check_failed')
    for pattern in row.get('required', ()):
        if re.search(pattern, answer) is None:
            reasons.append(f'missing_required:{pattern}')
    for pattern in row.get('forbidden', ()):
        if re.search(pattern, answer) is not None:
            reasons.append(f'contains_forbidden:{pattern}')
    if len(answer) > 500:
        reasons.append('long_answer')
    return {
        **row,
        'assistant_review': {
            'needs_closer_review': bool(reasons),
            'reasons': reasons,
            'repetition_metrics': metrics,
            'suggestion_only_not_manual_approval': True,
        },
    }


def review_rows(rows):
    assessed = [assess_review_row(row) for row in rows]
    flagged = [
        row for row in assessed
        if row['assistant_review']['needs_closer_review']
    ]
    return {
        'format': 'spora-review-assistant-v1',
        'scope': 'Flags only; never substitutes for human approval.',
        'turns': len(assessed),
        'flagged': len(flagged),
        'clean': len(assessed) - len(flagged),
        'rows': assessed,
    }


def read_jsonl(path):
    rows = []
    for line_number, line in enumerate(
        Path(path).read_text(encoding='utf-8').splitlines(),
        1,
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f'Invalid review JSONL at line {line_number}') from error
        if not isinstance(row, dict):
            raise ValueError(f'Review row must be an object at line {line_number}')
        rows.append(row)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('queue', type=Path)
    parser.add_argument('output', type=Path)
    options = parser.parse_args()
    if options.output.exists():
        raise FileExistsError('Preserve the previous review assistant report')
    result = review_rows(read_jsonl(options.queue))
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'turns': result['turns'],
        'flagged': result['flagged'],
        'clean': result['clean'],
        'output': str(options.output),
    }, ensure_ascii=False), flush=True)
