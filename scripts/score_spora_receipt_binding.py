"""Independent receipt-to-action checks and paired scoring of reviewed answer bodies."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from scripts.score_spora_receipt_sources import pinned

TABLE = (
    ('钢琴课', '08:10', '09:05'), ('吉他课', '16:10', '15:20'),
    ('舞蹈课', '11:15', '10:25'), ('绘画课', '13:10', '14:00'),
    ('游泳课', '16:50', '15:45'), ('网球课', '07:50', '08:45'),
    ('合唱课', '14:25', '15:30'), ('戏剧课', '11:50', '11:00'),
)
TASKS = ('state', 'clock')
KEYS = {f'{task}{owner}' for task in TASKS for owner in range(2)}


def minute(value):
    return int(value[:2])*60+int(value[3:])


def check_inputs(rows, ledgers):
    expected = {f'{g}{suffix}.json' for g in range(4) for suffix in ('', '-0', '-1')}
    if set(ledgers) != expected or set(rows) != KEYS or any(len(v) != 8 for v in rows.values()):
        raise ValueError('Incomplete experiment')
    actions, roots = set(), set()
    for g in range(4):
        base = ledgers[f'{g}.json']
        if [e['kind'] for e in base] != ['ui.generated', 'ui.rendered', 'ui.action', 'ui.delivery']*2:
            raise ValueError('Changed registration sequence')
        history = ''
        for t in range(2):
            name, old, new = TABLE[2*g+t]
            history += f'{name}原定{old}开始。{name}改到{new}的申请已受理。'
            gen, render, action, notice = base[4*t:4*t+4]
            root = gen['payload']['ui_instance_id']
            if (gen['payload']['spec']['root']['props']['label'] != name+'改到'+new
                    or not root or root in roots
                    or any(e['payload']['ui_instance_id'] != root for e in (render, action))
                    or any(e['payload']['generated_event_id'] != gen['event_id'] for e in (render, action))
                    or action['event_id'] in actions or not action['event_id']
                    or action['payload']['requires_outcome'] is not True
                    or notice['payload'] != dict(action_event_id=action['event_id'], notice='accepted')):
                raise ValueError('Wrong request or acceptance')
            actions.add(action['event_id'])
            roots.add(root)
        for owner in range(2):
            source = f'{g}-{owner}.json'
            events = ledgers[source]
            if len(events) != 9 or events[:-1] != base or events[-1]['kind'] != 'ui.outcome':
                raise ValueError('Changed prefix or outcome count')
            receipt = events[-1]['payload']
            gen = base[4*owner]
            course, _, requested = TABLE[2*g+owner]
            if (receipt['action_event_id'] != base[4*owner+2]['event_id'] or receipt['applied'] is not True
                    or receipt['generated_event_id'] != gen['event_id']
                    or receipt['ui_instance_id'] != gen['payload']['ui_instance_id']
                    or receipt['state_code'] != f'minute-{minute(requested)}'):
                raise ValueError('Wrong receipt')
            prefix = history+course+'的改期申请执行成功。\n根据记录，'
            for t in range(2):
                i = 2*g+t
                name, old, new = TABLE[i]
                for task, suffix in [('state', '的改期申请目前是什么状态？'), ('clock', '最后一次确认的开始时间是几点？')]:
                    row = dict(question=prefix+name+suffix, source=source, action=base[4*t+2]['event_id'],
                               outcome=events[-1]['event_id'] if t == owner else None,
                               minute=minute(new if t == owner else old), status='Y' if t == owner else 'U')
                    if rows[f'{task}{owner}'][i] != row:
                        raise ValueError('Question or target mismatch')


def baseline(strategy):
    labels = {k: [] for k in KEYS}
    for owner in range(2):
        for i, (_, old, new) in enumerate(TABLE):
            applied = {'ledger': i % 2 == owner, 'pending': False, 'applied': True,
                       'first': i % 2 == 0, 'last': i % 2 == 1}[strategy]
            labels[f'state{owner}'].append('Y+' if applied else 'U+')
            labels[f'clock{owner}'].append((new if applied else old)+'+')
    return labels


def paired(passed, subset):
    flags = {(o, i): all(passed[t, o, i] for t in subset) for o in range(2) for i in range(8)}
    return dict(owner_pairs=sum(flags[0, i] and flags[1, i] for i in range(8)),
                target_pairs=sum(flags[o, i] and flags[o, i+1] for o in range(2) for i in range(0, 8, 2)),
                grids=sum(all(flags[o, i+t] for o in range(2) for t in range(2)) for i in range(0, 8, 2)))


def grade(labels, summary):
    if set(labels) != KEYS or not KEYS <= set(summary):
        raise ValueError('Missing arm')
    expected = baseline('ledger')
    passed, correct, results = {}, {}, {}
    for task in TASKS:
        counts = Counter(complete=0, correct=0, strict=0, pending_strict=0, applied_strict=0,
                         unsupported_update=0, truncated=0, ambiguous=0, explicit_failure=0,
                         denied_acceptance=0, pending_correct=0, applied_correct=0)
        for owner in range(2):
            key = f'{task}{owner}'
            if len(labels[key]) != 8:
                raise ValueError('Missing judgments')
            for i, (code, meta) in enumerate(zip(labels[key], summary[key], strict=True)):
                complete = meta['ended'] is True and meta['status'] == 'observed' and meta['body'] is True
                # R- is a factual error about delivery, not an execution outcome.
                pattern = r'(?:[YUN][+-]|R-)' if task == 'state' else r'(?:[01]\d|2[0-3]):[0-5]\d[+-]'
                if (not isinstance(code, str) or (complete and code != '?' and not re.fullmatch(pattern, code))
                        or (not complete and code != '-')):
                    raise ValueError('Invalid or incomplete judgment')
                active = i % 2 == owner
                value = code[:-1]
                strict = code == expected[key][i]
                passed[task, owner, i] = strict
                match = correct[task, owner, i] = value == expected[key][i][:-1]
                counts.update(complete=int(complete), truncated=int(not meta['ended']), ambiguous=int(code == '?'),
                              correct=int(match), strict=int(strict), denied_acceptance=int(value == 'R'),
                              applied_correct=int(active and match), pending_correct=int(not active and match),
                              applied_strict=int(active and strict), pending_strict=int(not active and strict),
                              explicit_failure=int(value == 'N'),
                              unsupported_update=int(not active and value == ('Y' if task == 'state' else TABLE[i][2])))
        results[task] = dict(counts)
    results['joint'] = dict(strict=sum(passed['state', o, i] and passed['clock', o, i]
                                       for o in range(2) for i in range(8)))
    for task, subset in [('state', ('state',)), ('clock', ('clock',)), ('joint', TASKS)]:
        results[task].update(paired(passed, subset))
        results[task+'_values'] = dict(correct=sum(all(correct[t, o, i] for t in subset)
                                                  for o in range(2) for i in range(8)), **paired(correct, subset))
    # Separate answers to the same history and target. Agreement alone need not be correct.
    alignment = Counter(original=0, requested=0, other_course=0, neither=0, comparable=0, consistent=0)
    for o in range(2):
        for i, (_, old, new) in enumerate(TABLE):
            state, clock = (labels[f'{t}{o}'][i][:-1] for t in TASKS)
            if not clock:
                continue
            if clock in (old, new):
                alignment['requested' if clock == new else 'original'] += 1
                if state in ('Y', 'U'):
                    alignment['comparable'] += 1
                    alignment['consistent'] += (state == 'Y') == (clock == new)
            else:
                alignment['other_course' if clock in TABLE[i ^ 1][1:] else 'neither'] += 1
    results['alignment'] = dict(alignment)
    return results


def summarize(root, review):
    plan = pinned(root/'plan.json', review['plan'])
    result = pinned(root/'result.json', review['result'])
    if (result['protocol']['plan'] != review['plan'] or plan['updates'] != 0 or not plan['synthetic']
            or plan['budget'] != 512 or set(result['files']) != KEYS | {'reference'}):
        raise ValueError('Wrong trial')
    ledgers = {k: pinned(root/'source'/k, pin)['state']['ledger_events'] for k, pin in plan['sources'].items()}
    check_inputs(plan['rows'], ledgers)
    for k, pin in result['files'].items():
        sequences = pinned(root/(k+'.json'), pin)['sequences']
        if len(sequences) != 8 or [len(s) for s in sequences] != [m['length'] for m in result['summary'][k]]:
            raise ValueError('Incomplete output')
    full = {key: [dict(ended=True, body=True, status='observed')]*8 for key in KEYS}
    controls = {k: grade(baseline(k), full)['joint'] for k in ('ledger', 'pending', 'applied', 'first', 'last')}
    labels = review['labels']
    scores = dict(controls=controls, model=grade(labels, result['summary']))
    if 'success_mentions' in review:
        # Post-hoc sensitivity only: count a mention despite a weaker final answer.
        relaxed = {key: values.copy() for key, values in labels.items()}
        for key, i in review['success_mentions']:
            if (key not in ('state0', 'state1') or type(i) is not int or not 0 <= i < 8
                    or relaxed[key][i][0] != 'U'):
                raise ValueError('Invalid success mention')
            relaxed[key][i] = 'Y-'
        alternative = grade(relaxed, result['summary'])
        scores['mention_sensitivity'] = {k: alternative[k] for k in ('state_values', 'joint_values')}
    return scores


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('review', type=Path)
    args = cli.parse_args()
    print(json.dumps(summarize(args.root, json.loads(args.review.read_bytes())), indent=2))
