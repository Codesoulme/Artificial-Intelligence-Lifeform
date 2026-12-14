"""Check a local count-status run against project labels; emit only aggregates."""
import argparse
import json
from pathlib import Path

if __package__:
    from .score_spora_receipt_sources import pinned
else:
    from score_spora_receipt_sources import pinned


def totals(labels):
    return dict(n=len(labels), correct=sum(s[0] == '1' for s in labels),
                strict=labels.count('11'), incomplete=labels.count('--'))


def summarize(root, review):
    if review['source'] != 'synthetic_project_review' or len(review['labels']) != 4:
        raise ValueError('Expected four project-reviewed streams')
    result = pinned(root/'result.json', review['result'])
    if result['protocol']['plan'] != review['plan']:
        raise ValueError('Wrong plan')
    rows = pinned(root/'plan.json', review['plan'])['rows']
    unique, labels = {}, []
    for i, (inputs, marks) in enumerate(zip(rows, review['labels'], strict=True), 1):
        key = f'output-{i}.json'
        seqs = pinned(root/key, result['files'][key])['sequences']
        summary = result['summary'][key]
        if len(marks) != 8:
            raise ValueError('Expected eight labels per stream')
        for row, mark, seq, info in zip(inputs, marks, seqs, summary, strict=True):
            complete = info['ended'] is True and info['status'] == 'observed' and info['body'] is True
            if len(seq) != info['length'] or mark not in (('00', '01', '10', '11') if complete else ('--',)):
                raise ValueError('Inconsistent length or review label')
            pair = (seq, mark)
            if unique.setdefault(row['prompt'], pair) != pair:
                raise ValueError('Repeated prompt has different sequence or label')
            labels.append(mark)
    return dict(all=totals(labels), unique=totals([mark for _, mark in unique.values()]),
                by_position=[totals(labels[j::8]) for j in range(8)],
                by_stream=[totals(group) for group in review['labels']])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('review', type=Path)
    args = cli.parse_args()
    print(json.dumps(summarize(args.root, json.loads(args.review.read_bytes())), indent=2))
