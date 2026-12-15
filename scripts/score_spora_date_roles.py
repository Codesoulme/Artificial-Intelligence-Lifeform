"""Score visible final answers after audit_spora_date_roles --verify."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

if __package__:
    from .score_spora_effective_evidence import pinned
else:
    from score_spora_effective_evidence import pinned


KINDS = ('single', 'sum')
VIEWS = ('plain', 'roles')
SPLITS = {'dev': range(4, 8), 'test': range(8, 12)}
GROUPS = {f'{split}-{stage}-{view}': (cases, stage, view)
          for split, cases in SPLITS.items() for stage, view in product((0, 1), VIEWS)}


def grade(rows, labels, summaries):
    if any(set(groups) != set(GROUPS) for groups in (rows, labels, summaries)):
        raise ValueError('Incomplete review')
    answers = {}
    for name, (cases, stage, view) in GROUPS.items():
        for key, row, code, meta in zip(product(cases, KINDS), rows[name], labels[name],
                                        summaries[name], strict=True):
            i, kind = key
            if (row['case'], row['kind'], row['stage'], row['mode']) != (i, kind, stage, view):
                raise ValueError('Mismatched review order')
            complete = meta['ended'] is True and meta['status'] == 'observed' and meta['body'] is True
            if not complete:
                if code != '-----':
                    raise ValueError('Unfinished output')
            else:
                # Number, date assignment, operand selection, reported operation, grounded basis.
                number, date, operands, op, basis = code
                if (number not in '01' or date not in '01?' or operands not in '01?'
                        or op not in 'RASO?' or basis not in '01'):
                    raise ValueError('Unknown annotation')
                if basis == '1' and (date != '1' or operands != '1' or op != ('R' if kind == 'single' else 'A')):
                    raise ValueError('Contradictory basis')
            answers[i, kind, stage, view] = (code, not meta['ended'])
    out = {}
    for split, cases in SPLITS.items():
        for kind, view in product(KINDS, VIEWS):
            stages = []
            for stage in (0, 1):
                codes, trunc = zip(*(answers[i, kind, stage, view] for i in cases))
                stages.append(dict(correct=sum(c[0] == '1' for c in codes),
                                   strict=sum(c[0] == c[4] == '1' for c in codes),
                                   date=dict(Counter(c[1] for c in codes)),
                                   operands=dict(Counter(c[2] for c in codes)),
                                   operations=dict(Counter(c[3] for c in codes)),
                                   basis=sum(c[4] == '1' for c in codes),
                                   incomplete=codes.count('-----'), truncated=sum(trunc)))
            def strict(i, s):
                code, _ = answers[i, kind, s, view]
                return code[0] == code[4] == '1'

            pairs = [i for i in cases if strict(i, 0) and strict(i, 1)]
            out[f'{split}/{kind}/{view}'] = dict(before=stages[0], after=stages[1], pairs=pairs)
    return out


def summarize(root, parent, review):
    if review['source'] != 'synthetic_project_review':
        raise ValueError('Not a synthetic review')
    plan = pinned(root/'plan.json', review['plan'])
    result = pinned(root/'result.json', review['result'])
    old = pinned(parent/'result.json', plan['parent'])
    prior = pinned(parent/'plan.json', old['protocol']['plan'])
    if result['protocol']['plan'] != review['plan'] or plan['synthetic'] is not True:
        raise ValueError('Wrong protocol')
    summaries = {}
    for name in ('reference', *plan['rows']):
        if name in ('dev-0-plain', 'dev-1-plain'):
            continue
        data = pinned(root/(name+'.json'), result['files'][name])
        if name == 'reference':
            if data != pinned(parent/'reference.json', old['files'][name]):
                raise ValueError('Reference mismatch')
            continue
        summaries[name] = result['summary'][name]
        for seq, meta in zip(data['sequences'], summaries[name], strict=True):
            if len(seq) != meta['length']:
                raise ValueError('Wrong length')
    reused = {}
    for name in ('before', 'after-a', 'after-b'):
        data = pinned(parent/(name+'.json'), old['files'][name])
        for row, seq, meta in zip(prior['rows'][name], data['sequences'], old['summary'][name], strict=True):
            if row['mode'] != 'history':
                if len(seq) != meta['length']:
                    raise ValueError('Wrong parent length')
                reused[row['prompt']] = (dict(row, mode='plain'), meta)
    for name in ('dev-0-plain', 'dev-1-plain'):
        summaries[name] = []
        for row in plan['rows'][name]:
            original, meta = reused.pop(row['prompt'])
            if original != row:
                raise ValueError('Wrong development baseline')
            summaries[name].append(meta)
    return grade(plan['rows'], review['labels'], summaries)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('parent', type=Path)
    cli.add_argument('review', type=Path)
    args = cli.parse_args()
    print(json.dumps(summarize(args.root, args.parent, json.loads(args.review.read_bytes()))))
