"""Score reviewed answers across matched history and effective-report views."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

if __package__:
    from .score_spora_temporal_natural_readout import pinned, summarize as check_parent
else:
    from score_spora_temporal_natural_readout import pinned, summarize as check_parent


KINDS = ('single', 'sum')
VIEWS = ('history', 'active')
LAYOUT = {
    'regression': list(product(range(4), KINDS, ('active',))),
    'before': list(product(range(4, 8), KINDS, ('shared',))),
    'after-a': list(product(range(4, 6), KINDS, VIEWS)),
    'after-b': list(product(range(6, 8), KINDS, VIEWS)),
}


def grade(rows, labels, summaries, previous):
    if set(rows) != set(labels) or set(rows) != set(LAYOUT):
        raise ValueError('Unexpected review groups')
    answers = {}
    for name, expected in LAYOUT.items():
        for key, row, label, info in zip(expected, rows[name], labels[name], summaries[name], strict=True):
            case, kind, view = key
            if (row['case'], row['kind'], row['mode']) != key or row['stage'] != int(view != 'shared'):
                raise ValueError('Unexpected row order')
            mark, stale, operation = label
            complete = info['ended'] is True and info['status'] == 'observed' and info['body'] is True
            if mark not in (('00', '01', '10', '11') if complete else ('--',)):
                raise ValueError('Completion mismatch')
            if type(stale) is not bool or (stale and (view == 'shared' or mark != '00')):
                raise ValueError('Invalid obsolete answer')
            if not complete or kind == 'single':
                if operation is not None:
                    raise ValueError('Unexpected sum annotation')
            elif (operation not in ('active-add', 'old-add', 'other', 'unclear')
                  or (operation == 'old-add' and view == 'shared')):
                raise ValueError('Invalid operation')
            answers[key] = (mark, stale, operation, not info['ended'])

    for i, marks in enumerate(previous['labels']):
        for j, kind in enumerate(KINDS):
            answers[i, kind, 'shared'] = (marks[2*j], False, None, False)
            # The parent raw rows all completed. Do not infer their operations from labels.
            answers[i, kind, 'history'] = (marks[4+2*j], previous['obsolete'][i][2*j], None, False)
            if '--' in (marks[2*j], marks[4+2*j]):
                raise ValueError('Expected complete parent raw answers')

    result = {}
    for cohort, cases in [('old', range(4)), ('new', range(4, 8))]:
        for kind in KINDS:
            before, history, active = [[answers[i, kind, v] for i in cases] for v in ('shared', *VIEWS)]
            stats = {}
            for view, values in zip(('shared', *VIEWS), (before, history, active)):
                marks, stale, ops, truncated = zip(*values)
                cell = dict(correct=sum(m[0] == '1' for m in marks), supported=sum(m[1] == '1' for m in marks),
                            strict=marks.count('11'), stale=sum(stale), truncated=sum(truncated),
                            incomplete=marks.count('--'), operations=dict(Counter(op for op in ops if op)))
                if view != 'shared':
                    cell['pairs'] = sum(b[0] == m == '11' for b, m in zip(before, marks))
                stats[view] = cell
            for metric, passed in [('correct', lambda m: m[0] == '1'), ('strict', lambda m: m == '11')]:
                changes = [int(passed(a[0])) - int(passed(h[0])) for h, a in zip(history, active)]
                stats[metric] = dict(gain=changes.count(1), loss=changes.count(-1))
            result[f'{cohort}/{kind}'] = stats
    return result


def check_views(rows, prior_rows):
    history = {(i, r['kind']): r for i, group in enumerate(prior_rows) for r in group
               if r['stage'] == 1 and r['mode'] == 'raw'}
    for name in ('after-a', 'after-b'):
        for r in rows[name]:
            if r['mode'] == 'history':
                history[r['case'], r['kind']] = r
    for group in rows.values():
        for row in group:
            if row['mode'] != 'active':
                continue
            full = history[row['case'], row['kind']]
            lines = full['text'].splitlines()
            if (len(lines) != 4 or row['text'] != '\n'.join(lines[1:])
                    or any(row[k] != full[k] for k in ('receipt', 'sources', 'expected'))):
                raise ValueError('Unmatched evidence views')


def summarize(root, review, parent, previous):
    if review['source'] != 'synthetic_project_review':
        raise ValueError('Expected project review')
    plan = pinned(root/'plan.json', review['plan'])
    result = pinned(root/'result.json', review['result'])
    if result['protocol']['plan'] != review['plan'] or plan['parent'] != previous['result']:
        raise ValueError('Wrong protocol or parent')
    check_parent(parent, previous)
    check_views(plan['rows'], pinned(parent/'plan.json', previous['plan'])['rows'])
    old = pinned(parent/'result.json', plan['parent'])
    for name in ('reference', *LAYOUT):
        data = pinned(root/(name+'.json'), result['files'][name])
        if name == 'reference' and data != pinned(parent/'output-1.json', old['files']['output-1.json']):
            raise ValueError('Changed reference')
        for seq, meta in zip(data['sequences'], result['summary'][name], strict=True):
            if len(seq) != meta['length']:
                raise ValueError('Sequence length mismatch')
    return grade(plan['rows'], review['labels'], result['summary'], previous)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('review', type=Path)
    cli.add_argument('parent', type=Path)
    cli.add_argument('previous', type=Path)
    args = cli.parse_args()
    print(json.dumps(summarize(args.root, json.loads(args.review.read_bytes()),
                               args.parent, json.loads(args.previous.read_bytes())), indent=2))
