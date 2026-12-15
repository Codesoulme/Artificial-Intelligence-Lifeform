"""Score visible final answers after audit_spora_date_roles --verify."""
import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path

if __package__:
    from .score_spora_effective_evidence import pinned
else:
    from score_spora_effective_evidence import pinned


KINDS = ('single', 'sum')
# Retrospective binding of the verified, positional 2026-12-15 review.
BINDINGS = '15ab234ca4301ed9bec60a66210cb2b5abc6d33e6e13bf7aef5152f5e791265b'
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


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def records(root, parent, review):
    if review['source'] != 'synthetic_project_review':
        raise ValueError('Not a synthetic review')
    plan = pinned(root/'plan.json', review['plan'])
    result = pinned(root/'result.json', review['result'])
    old = pinned(parent/'result.json', plan['parent'])
    prior = pinned(parent/'plan.json', old['protocol']['plan'])
    if result['protocol']['plan'] != review['plan'] or plan['synthetic'] is not True:
        raise ValueError('Wrong protocol')
    rows, labels = plan['rows'], review['labels']
    if set(rows) != set(GROUPS) or set(labels) != set(GROUPS):
        raise ValueError('Incomplete review')
    if pinned(root/'reference.json', result['files']['reference']) != pinned(
            parent/'reference.json', old['files']['reference']):
        raise ValueError('Reference mismatch')
    outputs = {}
    fresh = [g for g in GROUPS if g not in ('dev-0-plain', 'dev-1-plain')]
    for reused, folder, source, run, batches in (
            (True, parent, prior, old, ('before', 'after-a', 'after-b')),
            (False, root, plan, result, fresh)):
        for batch in batches:
            file_pin = run['files'][batch]
            data = pinned(folder/(batch+'.json'), file_pin)
            items = zip(source['rows'][batch], data['sequences'], run['summary'][batch], strict=True)
            for offset, (row, seq, meta) in enumerate(items):
                if reused and row['mode'] == 'history':
                    continue
                if len(seq) != meta['length'] or row['prompt'] in outputs:
                    raise ValueError('Invalid or duplicate generation')
                origin = dict(batch=batch, offset=offset, file=file_pin, sequence=digest(seq),
                              meta=meta, reused=reused)
                outputs[row['prompt']] = (dict(row, mode='plain') if reused else row, origin)
    bound = {name: [] for name in GROUPS}
    for name in GROUPS:
        for row, code in zip(rows[name], labels[name], strict=True):
            if row['prompt'] not in outputs:
                raise ValueError('Missing generation')
            original, origin = outputs.pop(row['prompt'])
            if original != row:
                raise ValueError('Wrong development baseline')
            bound[name].append(dict(row=row, code=code, **origin))
    if outputs:
        raise ValueError('Unused generations')
    return bound


def aggregate(bound, expected):
    if digest(bound) != expected:
        raise ValueError('Changed review bindings')
    def column(key):
        return {g: [item[key] for item in group] for g, group in bound.items()}
    return grade(column('row'), column('code'), column('meta'))


def table(bound):
    groups = [f'test-{stage}-{view}' for view, stage in product(VIEWS, (0, 1))]
    for items in zip(*(bound[g] for g in groups), strict=True):
        first = items[0]['row']
        if first['kind'] == 'sum':
            cells = [f"{x['row']['expected']} / `{x['code']}`" for x in items]
            print('|', first['case'], '|', ' | '.join(cells), '|')


def summarize(root, parent, review):
    return aggregate(records(root, parent, review), BINDINGS)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('parent', type=Path)
    cli.add_argument('review', type=Path)
    cli.add_argument('--table', action='store_true')
    args = cli.parse_args()
    bound = records(args.root, args.parent, json.loads(args.review.read_bytes()))
    stats = aggregate(bound, BINDINGS)
    if args.table:
        table(bound)
    else:
        print(json.dumps(stats))
