"""Aggregate reviewed final answers, not substrings or hidden reasoning."""
import argparse
from itertools import product
import json
from pathlib import Path

if __package__:
    from .score_spora_count_status import pinned, summarize as check_review
else:
    from score_spora_count_status import pinned, summarize as check_review


CELLS = list(product((0, 1), ('single', 'sum'), ('raw', 'attributed')))


def grade(rows, labels, obsolete, summaries):
    if len(rows) != 4:
        raise ValueError('Expected four histories')
    groups = {}
    for group, marks, stale, info in zip(rows, labels, obsolete, summaries, strict=True):
        cells = [(r['stage'], r['kind'], r['mode']) for r in group]
        if cells != CELLS or len(stale) != 4:
            raise ValueError('Unexpected review order')
        for j, ((stage, kind, mode), mark, meta) in enumerate(zip(cells, marks, info, strict=True)):
            name = f'{kind}/{mode}'
            entry = groups.setdefault(name, dict(before=[], after=[], pairs=0, obsolete=0))
            entry['after' if stage else 'before'].append((mark, meta['ended']))
            if stage:
                old = stale[j-4]
                if type(old) is not bool or (old and mark != '00'):
                    raise ValueError('Obsolete conclusion must be a completed, unsupported error')
                entry['obsolete'] += old
                entry['pairs'] += marks[j-4] == mark == '11'

    def counts(values):
        return dict(n=len(values), correct=sum(m[0] == '1' for m, _ in values),
                    supported=sum(m[1] == '1' for m, _ in values),
                    strict=sum(m == '11' for m, _ in values),
                    incomplete=sum(m == '--' for m, _ in values),
                    truncated=sum(not ended for _, ended in values))

    for entry in groups.values():
        for stage in ('before', 'after'):
            entry[stage] = counts(entry[stage])
    return groups


def summarize(root, review):
    # Reuse the existing sequence, completion and label checks for 4x8 runs.
    checked = check_review(root, review)
    if checked['unique']['n'] != 32:
        raise ValueError('Expected 32 distinct inputs')
    rows = pinned(root/'plan.json', review['plan'])['rows']
    result = pinned(root/'result.json', review['result'])
    summaries = [result['summary'][f'output-{i}.json'] for i in range(1, 5)]
    return grade(rows, review['labels'], review['obsolete'], summaries)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('review', type=Path)
    args = cli.parse_args()
    print(json.dumps(summarize(args.root, json.loads(args.review.read_bytes())), indent=2))
