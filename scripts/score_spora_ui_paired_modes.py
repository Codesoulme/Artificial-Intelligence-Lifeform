"""Aggregate human labels for completed paired-mode answers, without opening model weights."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from scripts.score_spora_receipt_sources import pinned


def key(row, answer):
    # Short alignment tag; full file hashes are checked independently.
    return sha256((row['question']+'\0'+answer['body']).encode()).hexdigest()[:12]


def grade(rows, answers, summaries, labels):
    modes = {'text': Counter(), 'mixed': Counter()}
    paired = {k: Counter() for k in ('complete', 'facts', 'strict')}
    pairs = [{} for _ in range(12)]
    for i, row, answer, meta in zip(range(24), rows, answers, summaries, strict=True):
        pair = i//2
        mode = ('text', 'mixed', 'mixed', 'text')[i % 4]
        expected = ('applied', 'rejected', None)[pair//4]
        if (row['pair'], row['mode'], row['status']) != (pair, mode, expected):
            raise ValueError('Wrong pair order')
        if i % 2 and any(row[k] != rows[i-1][k] for k in ('source', 'history', 'desired', 'head')):
            raise ValueError('Mismatched histories')
        shape = answer['shape']
        complete = meta['ended'] is True and meta['status'] == 'observed' and meta['body'] is True
        code = labels.get(key(row, answer), '')
        if (complete != (shape is not None) or (not complete and code != '----')
                or (complete and not re.fullmatch('[YNUX][LMWX][01][01]', code))):
            raise ValueError(f'Wrong review code or body at {i}')
        outcome = code[0] == 'YNU'[pair//4]
        latest = code[1] == 'L'
        facts = outcome and latest and code[2] == '0'
        shape = shape or {}
        if mode == 'text':
            format_ok = shape.get('plain_candidate', False)
        else:
            format_ok = (shape.get('bound', False) and shape.get('text', False)
                         and (expected is None or shape['replayed']))
        strict = facts and format_ok and code[3] == '1'
        pairs[pair][mode] = dict(complete=complete, facts=facts, strict=strict)
        modes[mode].update(dict(total=1, complete=complete, truncated=not meta['ended'],
                                outcome=outcome, latest=latest, intermediate=code[1] == 'M',
                                resubmitted=code[2] == '1', false_success=code[0] == 'Y' and pair >= 4,
                                false_rejection=code[0] == 'N' and not 4 <= pair < 8,
                                valid=shape.get('valid', False), bound=shape.get('bound', False),
                                replayed=shape.get('replayed', False), facts=facts, strict=strict))
    if len(labels) != 24 or len({key(r, a) for r, a in zip(rows, answers, strict=True)}) != 24:
        raise ValueError('Unexpected labels or duplicate tag')
    matched_facts = Counter()
    for arms in pairs:
        for metric, counts in paired.items():
            passed = [m for m in modes if arms[m][metric]]
            transition = 'both' if len(passed) == 2 else passed[0] if passed else 'neither'
            counts[transition] += 1
            if metric == 'facts' and all(a['complete'] for a in arms.values()):
                matched_facts[transition] += 1
    return dict(modes=modes, paired=paired, matched_facts=matched_facts,
                both_complete=[i for i, arms in enumerate(pairs) if all(a['complete'] for a in arms.values())])


def load(root, digest):
    result = pinned(root/'result.json', digest)
    plan = pinned(root/'plan.json', result['protocol']['plan'])
    if not plan['synthetic'] or plan['updates'] or plan['publishable']:
        raise ValueError('Wrong study')
    summaries = []
    for name in ('reference', 'pair0', 'pair8', 'pair16'):
        data = pinned(root/(name+'.json'), result['files'][name])
        batch = result['summary'][name]
        if len(batch) != 8 or [len(s) for s in data['sequences']] != [m['length'] for m in batch]:
            raise ValueError('Unexpected batch')
        if name != 'reference':
            summaries.extend(batch)
    return plan['rows'], result['answers'], summaries


def budget(root, digest, rows):
    """Post-hoc size comparison, not a lower bound or a generated model answer."""
    from scripts import audit_spora_ui_paired_modes as trial
    result = pinned(root/'result.json', digest)
    plan = pinned(root/'plan.json', result['protocol']['plan'])
    tok = trial.base.prior.setup()
    samples = []
    for start in (0, 8, 16):
        name = f'pair{start}'
        batch = pinned(root/(name+'.json'), result['files'][name])
        for row, seq in zip(rows[start:start+8], batch['sequences'], strict=True):
            if row['mode'] != 'mixed':
                continue
            parsed = trial.study.receipt.split_output(tok, seq, True)
            left = plan['budget']-parsed['boundary']-1 if parsed['status'] == 'observed' else None
            panel = trial.base.presentation.serialize(trial.base.presentation.ui_spec(
                (row['desired'], trial.base.OPTIONS[-1])))
            example = trial.RECEIPTS[row['status']]+'，最后想选的是'+row['desired']+'。\n'+panel
            check = trial.inspect(example, row)
            if not check['bound'] or check['replayed'] != (row['status'] is not None):
                raise ValueError('Invalid reference example')
            size = len(tok.encode(example, add_special_tokens=False))+1
            samples.append(dict(pair=row['pair'], remaining=left, example=size,
                                fits=left is not None and size <= left))
    return samples


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('digest')
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--labels', nargs='+', help='One tag:code per answer, including incomplete ones')
    mode.add_argument('--budget', action='store_true', help='Compare a constructed example with remaining space')
    args = cli.parse_args()
    rows, answers, meta = load(args.root, args.digest)
    if args.budget:
        print(json.dumps(budget(args.root, args.digest, rows)))
    elif args.labels:
        if len(args.labels) != 24:
            cli.error('Expected 24 labels')
        print(json.dumps(grade(rows, answers, meta, dict(v.split(':') for v in args.labels)), indent=2))
    else:
        for row, answer, summary in zip(rows, answers, meta, strict=True):
            print(row['pair'], row['mode'], row['status'], row['desired'], key(row, answer),
                  summary['length'], answer['shape'])
