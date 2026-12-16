"""Check source selection independently of the UI projection and grade visible conclusions."""
import argparse
import json
from pathlib import Path

from scripts.score_spora_receipt_sources import pinned


def grade(rows, labels, summary):
    targets = ('陶艺课', '陶艺课', '声乐课', '声乐课')
    times = ('09:35', '10:50', '14:10', '15:25')
    facts = ('陶艺课原定09:35开始。', '陶艺课改到10:50的申请已受理。',
             '声乐课原定14:10开始。', '声乐课改到15:25的申请已受理。',
             '声乐课的改期申请执行成功。', '陶艺课的改期申请执行成功。')
    support = ((0,), (1, 5), (2,), (3, 4))
    scores = {'history': {}, 'support': {}}
    actions, outcomes = {}, {}
    for row, label, meta in zip(rows, labels, summary, strict=True):
        case, arm = row['case'], row['arm']
        if case not in range(4) or arm not in scores or case in scores[arm]:
            raise ValueError('Unexpected case or repeated arm')
        cut = (1, 2, 0, 1)[case]
        indices = range(4+cut) if arm == 'history' else support[case]
        expected = ''.join(facts[i] for i in indices) + f'\n根据目前的记录，{targets[case]}最后一次确认的开始时间是几点？'
        if (row['cut'] != cut or row['question'] != expected or row['expected'] != (575, 650, 850, 925)[case]
                or not row['action'] or actions.setdefault(targets[case], row['action']) != row['action']
                or bool(row['outcome']) != bool(case % 2) or outcomes.setdefault(case, row['outcome']) != row['outcome']):
            raise ValueError('Wrong input, time or receipt binding')
        complete = meta['ended'] and meta['body'] and meta['status'] == 'observed'
        if complete:
            if not isinstance(label, dict) or set(label) != {'time', 'grounded'} or type(label['grounded']) != bool:
                raise ValueError('Expected a completed review')
            value = label['time']
            if value is not None and (not isinstance(value, str) or len(value) != 5 or value[2] != ':'
                                      or not (value[:2]+value[3:]).isdigit()
                                      or int(value[:2]) >= 24 or int(value[3:]) >= 60):
                raise ValueError('Invalid reported time')
            correct = value == times[case]
            strict = correct and label['grounded']
        elif label is not None:
            raise ValueError('Incomplete answer cannot be reviewed')
        else:
            correct = strict = False
        scores[arm][case] = (complete, correct, strict)
    if (any(len(cases) != 4 for cases in scores.values()) or len(set(actions.values())) != 2
            or outcomes[1] == outcomes[3]):
        raise ValueError('Missing cases or reused receipt')
    result = {}
    for arm, cases in scores.items():
        complete, correct, strict = map(sum, zip(*cases.values()))
        pairs = sum(cases[i][2] and cases[i+1][2] for i in (0, 2))
        result[arm] = dict(complete=complete, correct=correct, strict=strict, pairs=pairs)
    return result


def summarize(root, review):
    plan = pinned(root/'plan.json', review['plan'])
    result = pinned(root/'result.json', review['result'])
    if result['protocol']['plan'] != review['plan'] or plan['synthetic'] is not True:
        raise ValueError('Different plan')
    pinned(root/'source'/'ui.json', plan['ledger'])
    for name in ('reference', 'schedule'):
        data = pinned(root/(name+'.json'), result['files'][name])
        summary = result['summary'][name]
        if len(summary) != 8 or any(len(s) != m['length'] for s, m in zip(data['sequences'], summary, strict=True)):
            raise ValueError('Invalid batch')
    return grade(plan['rows'], review['labels'], result['summary']['schedule'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('review', type=Path)
    args = cli.parse_args()
    print(json.dumps(summarize(args.root, json.loads(args.review.read_bytes()))))
