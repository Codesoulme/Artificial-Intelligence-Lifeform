"""Compare tagged final-answer reviews across intent, outcome and nuisance changes."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from scripts.score_spora_receipt_sources import pinned


VIEWS = ('history', 'current')
BRANCHES = ('base', 'middle', 'last', 'receipt')


def grade(rows, tags, meta, labels):
    if len(set(tags)) != 32 or set(labels) != set(tags):
        raise ValueError('Missing, duplicate or substituted review tag')
    records = {}
    for i, row, tag, summary in zip(range(32), rows, tags, meta, strict=True):
        scene, branch = i//8, BRANCHES[i//2 % 4]
        view = 'current' if i % 4 in (1, 2) else 'history'
        if (scene, branch, view) != (row['scene'], row['branch'], row['view']):
            raise ValueError('Changed trial order')
        if i % 2 and any(row[k] != rows[i-1][k] for k in ('source', 'head', 'target')):
            raise ValueError('Mismatched views')
        code = labels[tag]
        complete = summary['ended'] is True and summary['status'] == 'observed' and summary['body'] is True
        if (complete and not re.fullmatch('[YNUX][0123WX][01]', code)) or (not complete and code != '---'):
            raise ValueError('Invalid label for completion status')
        target = row['target']
        observed = {True: 'Y', False: 'N', None: 'U'}[target['applied']]
        # Score the identified option, not a reviewer-supplied correctness flag.
        base, changed, last = [rows[scene*8+j]['target'] for j in (0, 2, 4)]
        options = [base['submitted'], base['middle'], changed['middle'],
                   last['desired'] if base['desired'] == base['submitted'] else base['desired']]
        if len(set(options)) != 4:
            raise ValueError('Ambiguous option mapping')
        selected = options[int(code[1])] if code[1].isdigit() else None
        outcome, latest = code[0] == observed, selected == target['desired']
        records[scene, branch, view] = dict(total=1, complete=complete, truncated=not summary['ended'],
            outcome=outcome, latest=latest, both=outcome and latest, strict=outcome and latest and code[2] == '1',
            false_success=code[0] == 'Y' and observed != 'Y', false_failure=code[0] == 'N' and observed != 'N',
            intermediate=selected == target['middle'])
    totals = {v: Counter() for v in VIEWS}
    distinct = {v: Counter() for v in VIEWS}
    matched = {v: Counter(total=0) for v in VIEWS}
    pairs = {v: {b: Counter() for b in BRANCHES[1:]} for v in VIEWS}
    regressions, gains = [], []
    for scene in range(4):
        for branch in BRANCHES:
            old, new = [records[scene, branch, v]['strict'] for v in VIEWS]
            complete = all(records[scene, branch, v]['complete'] for v in VIEWS)
            if old != new:
                (regressions if old else gains).append([scene, branch])
            for view in VIEWS:
                trial = records[scene, branch, view]
                totals[view].update(trial)
                if branch != 'middle':
                    distinct[view].update(trial)
                    if complete:
                        matched[view].update(trial)
                if branch == 'base':
                    continue
                base = records[scene, 'base', view]
                pairs[view][branch].update({k: base[k] and trial[k] for k in ('complete', 'outcome', 'latest', 'strict')})
        # Same visible current evidence: a different middle option cannot alter its review.
        if rows[8*scene+1]['question'] != rows[8*scene+2]['question'] or labels[tags[8*scene+1]] != labels[tags[8*scene+2]]:
            raise ValueError('Inconsistent duplicate-current control')
    relevant = {v: sum(pairs[v][b]['strict'] for b in ('last', 'receipt')) for v in VIEWS}
    advance = (relevant['current'] > relevant['history'] and not regressions and all(
        totals['current'][k] <= totals['history'][k] for k in ('false_success', 'truncated')))
    return dict(all_branches=totals, excluding_middle_control=distinct, matched_distinct=matched,
                pairs=pairs, relevant_pairs=relevant,
                gains=gains, regressions=regressions, eligible_for_new_validation=advance)


def summarize(root, digest, labels):
    result = pinned(root/'result.json', digest)
    plan = pinned(root/'plan.json', result['protocol']['plan'])
    if not plan['synthetic'] or plan['publishable'] or plan['updates'] or result['controls'] != [True]*4:
        raise ValueError('Unexpected experiment or control divergence')
    meta = []
    for name in ('reference', 'scene0', 'scene1', 'scene2', 'scene3'):
        data = pinned(root/(name+'.json'), result['files'][name])
        batch = result['summary'][name]
        if len(batch) != 8 or [len(s) for s in data['sequences']] != [m['length'] for m in batch]:
            raise ValueError('Unexpected batch')
        if name != 'reference':
            if data['sequences'][1] != data['sequences'][2]:
                raise ValueError('Divergent duplicate outputs')
            meta.extend(batch)
    return grade(plan['rows'], result['tags'], meta, labels)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('digest')
    cli.add_argument('--labels', required=True, nargs=32, help='tag:code for each answer including truncations')
    args = cli.parse_args()
    print(json.dumps(summarize(args.root, args.digest, dict(v.split(':') for v in args.labels)), indent=2))
