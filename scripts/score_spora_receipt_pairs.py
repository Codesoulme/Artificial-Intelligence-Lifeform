"""Independent clock grid, natural-answer review and paired stop checks."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import re

from scripts.score_spora_receipt_sources import pinned

TIMES = (('口琴课', '08:05', '09:20'), ('剪纸课', '17:50', '16:15'),
         ('排球课', '11:40', '10:15'), ('皮具课', '13:35', '15:00'))
MASKS = ('00', '10', '01', '11')


def passed(code, meta, expected):
    complete = meta['ended'] and meta['status'] == 'observed' and meta['body']
    if not complete:
        if code != '-':
            raise ValueError('Cannot credit incomplete output')
        return False, False
    if expected is None:
        if code not in ('pass', 'fail'):
            raise ValueError('Expected a language judgment')
        return code == 'pass', code == 'pass'
    if not isinstance(code, str) or not re.fullmatch(r'(?:[01]\d|2[0-3]):[0-5]\d[+-]|\?', code):
        raise ValueError('Invalid time judgment')
    return code[:-1] == expected, code == expected+'+'


def grade(rows, summary, labels, *, support=False):
    counts = Counter(total=0, complete=0, correct=0, strict=0, false_update=0, truncated=0)
    states = {}
    groups = ['support'] if support else ['test0', 'test1']
    for group in groups:
        if len(rows[group]) != 8:
            raise ValueError('Expected full batch')
        for i, (row, code, meta) in enumerate(zip(rows[group], labels[group], summary[group], strict=True)):
            k = (i//4 if support else int(group[-1]))*2 + i % 2
            name, old, new = TIMES[k]
            own = i % 4 >= 2 if support else MASKS[i//2][k % 2] == '1'
            other = False if support else MASKS[i//2][1-k % 2] == '1'
            expected = new if own else old
            if (name not in row['question'].split('\n')[-1]
                    or row['positive'] != int(expected[:2])*60+int(expected[3:])
                    or (not support and (bool(row['outcome']) != own or row['target'] != k % 2))):
                raise ValueError('Independent target mismatch')
            correct, strict = passed(code, meta, expected)
            counts.update(total=1, complete=int(code != '-'), correct=int(correct), strict=int(strict),
                          false_update=int(not own and code[:-1] == new), truncated=int(not meta['ended']))
            states[k, own, other] = strict
    others = [False] if support else [False, True]
    counts['own'] = sum(states[k, False, b] and states[k, True, b] for k in range(4) for b in others)
    if not support:
        counts['unrelated'] = sum(states[k, a, False] and states[k, a, True] for k in range(4) for a in others)
    return dict(counts)


def controls(meta, labels):
    expected = [None]*4+['08:25', '09:25', '08:25', '09:25']
    return [passed(code, m, t)[1] for code, m, t in zip(labels, meta, expected, strict=True)]


def training_summary(candidate, cfg):
    order = list(range(cfg['steps']))
    random.Random(cfg['seed']).shuffle(order)
    if ([s['index'] for s in candidate['steps']] != order
            or any(not (math.isfinite(s['loss']) and 0 < s['norm'] < math.inf) for s in candidate['steps'])):
        raise ValueError('Unexpected updates')
    before, after = [[a-b for a, b in candidate[key]] for key in ('before', 'after')]
    if len(before) != len(order) or len(after) != len(order) or not all(map(math.isfinite, before+after)):
        raise ValueError('Missing or nonfinite clock scores')
    change = [b-a for a, b in zip(before, after, strict=True)]
    return dict(before=sum(a > 0 for a in before), after=sum(b > 0 for b in after),
                improved=sum(d > 0 for d in change), mean_delta=sum(change)/len(change))


def score(root, review):
    plan = pinned(root/'plan.json', review['plan'])
    parent = pinned(root/'parent.json', review['parent'])
    candidate = pinned(root/'candidate.json', review['candidate'])
    verified = pinned(root/'verified.json', review['verified'])
    if (parent['protocol']['plan'] != review['plan'] or verified['candidate'] != review['candidate']
            or candidate['binding']['plan'] != review['plan'] or candidate['binding']['parent'] != review['parent']
            or candidate['rollback']['files']['rollback'] != parent['files']['control']
            or verified['files']['reload'] != candidate['files']['test0']):
        raise ValueError('Wrong trial or replay')
    for name, pin in plan['sources'].items():
        pinned(root/'source'/name, pin)
    pinned(root/'reload.json', verified['files']['reload'])
    pinned(root/'candidate/rollback.json', candidate['rollback']['files']['rollback'])
    results, checks = {}, {}
    for name, result in [('parent', parent), ('candidate', candidate)]:
        for key, pin in result['files'].items():
            doc = pinned(root/name/(key+'.json'), pin)
            if [len(s) for s in doc['sequences']] != [r['length'] for r in result['summary'][key]]:
                raise ValueError('Mismatch in stored sequence lengths')
        labels = review['labels'][name]
        if set(labels) != set(result['files'])-{'reference'}:
            raise ValueError('Incomplete review')
        results[name] = grade(plan['rows'], result['summary'], labels)
        checks[name] = controls(result['summary']['control'], labels['control'])
    results['support'] = grade(plan['rows'], parent['summary'], review['labels']['parent'], support=True)
    p, c = results['parent'], results['candidate']
    lost = [i for i, (a, b) in enumerate(zip(checks['parent'], checks['candidate'], strict=True)) if a and not b]
    stops = dict(no_gain=c['own'] <= max(p['own'], 2*results['support']['own']),
                 unrelated=c['unrelated'] < p['unrelated'], false_update=c['false_update'] > p['false_update'],
                 truncation=c['truncated'] > p['truncated'], control_loss=lost)
    return dict(**results, controls=checks, stops=stops, stop=any(stops.values()),
                training=training_summary(candidate, plan['config']))


def inspect(root, review, answers):
    from scripts import train_spora_receipt_pairs as training
    trial = training.trial
    tok = trial.setup()
    batches, examples = trial.checked(root, tok, review['plan'])
    parent = trial.baseline(root, tok, review['plan'], batches, review['parent'])
    binding = dict(plan=review['plan'], parent=review['parent'], trainer=trial.audit.sha(Path(training.__file__)))
    training.verify(root, tok, batches, examples, binding, parent, review['candidate'], False)
    verified = pinned(root/'verified.json', review['verified'])
    trial.measure(root, tok, dict(reload=batches['test0']), saved=verified)
    if answers:
        for arm in ('parent', 'candidate'):
            data = pinned(root/(arm+'.json'), review[arm])
            for key in review['labels'][arm]:
                seqs = pinned(root/arm/(key+'.json'), data['files'][key])['sequences']
                for i, seq in enumerate(seqs):
                    body = trial.study.receipt.split_output(tok, seq, True)
                    text = body['answer'] if body['ended'] and body['status'] == 'observed' else '-'
                    print(arm, key, i, ' '.join(text.split()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('review', type=Path)
    cli.add_argument('--verify', action='store_true')
    cli.add_argument('--answers', action='store_true')
    args = cli.parse_args()
    review = json.loads(args.review.read_text(encoding='utf-8'))
    result = score(args.root, review)
    if args.verify or args.answers:
        inspect(args.root, review, args.answers)
    print(json.dumps(result, indent=2))
