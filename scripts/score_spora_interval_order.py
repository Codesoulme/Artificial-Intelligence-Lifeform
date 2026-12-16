"""Check the two orders independently and compare non-blind, synthetic body reviews."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from scripts.score_spora_receipt_sources import pinned
from spora.generation_trace import split_output

PLAN = '439afcee1f769abab3b715d309df1a56f80df593eb89291cdb77ec67fbfd896d'


def check(rows):
    if len(rows) != 32 or len({row['question'] for row in rows}) != 32:
        raise ValueError('Expected 16 distinct pairs')
    names = {}
    for i in range(0, 32, 2):
        a, b = rows[i:i+2]
        intro, *facts, query = a['question'].splitlines()
        case, index = divmod(i, 16)
        target, scenario = divmod(index//2, 4)
        pair = tuple(line[4:-4] for line in facts[:2])
        if len(set(pair)) != 2 or names.setdefault(case, pair) != pair:
            raise ValueError('Changed subjects')
        if facts[:2] != [f'周一早上{n}在甲组。' for n in pair]:
            raise ValueError('Unexpected initial roster')
        current = scenario == 3
        missing = scenario == 2
        if intro != ('仅有周一和周五的名单，中间记录缺失。' if missing else '本周名单和全部转组记录如下。'):
            raise ValueError('Invalid coverage')
        if query != pair[target]+('周五在甲组吗？' if current else '从周一早上到周五一直都在甲组吗？'):
            raise ValueError('Changed question')
        changes = facts[2:-2]
        expected_changes = []
        if not missing:
            mover = pair[case if current else scenario]
            expected_changes.append(f'周二{mover}转到乙组。')
            if not current:
                expected_changes.append(f'周三{mover}转回甲组。')
        if changes != expected_changes:
            raise ValueError('Unexpected event')
        state = dict.fromkeys(pair, '甲')
        retained = set(pair)
        for line in changes:
            subject, group = re.fullmatch(r'周[二三](.+?)转[到回]([甲乙])组。', line).groups()
            state[subject] = group
            if group == '乙':
                retained.discard(subject)
        if facts[-2:] != [f'周五{n}在{state[n]}组。' for n in pair]:
            raise ValueError('Wrong endpoint')
        answer = state[pair[target]] == '甲' if current else pair[target] in retained
        key = 'U' if missing else 'Y' if answer else 'N'
        grouped = [line for name in pair for line in facts if name in line]
        if b['question'].splitlines() != [intro, *grouped, query]:
            raise ValueError('Different evidence or order')
        for row, order in ((a, 'time'), (b, 'entity')):
            if row != dict(case=case, target=target, order=order, question=row['question'],
                           scenario=('first', 'second', 'gap', 'now')[scenario], expected=key):
                raise ValueError('Incorrect key or metadata')
    if len(set(names[0]+names[1])) != 4:
        raise ValueError('Overlapping names')


def grade(rows, labels):
    check(rows)
    metrics = {'time': {}, 'entity': {}}
    for row, code in zip(rows, labels, strict=True):
        if not re.fullmatch(r'---|[YNUA][01][01]', code):
            raise ValueError('Unknown review code')
        good = code[0] == row['expected']
        if code[2] == '1' and not good:
            raise ValueError('Wrong verdict marked strict')
        scope = row['scenario'] if row['scenario'] in ('gap', 'now') else 'interval'
        counts = metrics[row['order']].setdefault(scope, Counter())
        counts.update(n=1, ended=code != '---', restated=code[1] == '1', correct=good,
                      strict=code[2] == '1', negative_pass=code == 'N11' or code == 'N01')
    for j, group in enumerate(metrics.values()):
        pairs = [(i, i+2) for i in range(j, 32, 8)]
        group['mover_pairs'] = dict(ended=sum('---' not in (labels[i], labels[k]) for i, k in pairs),
            correct=sum(all(labels[p][0] == rows[p]['expected'] for p in pair) for pair in pairs),
            strict=sum(labels[i][2] == labels[k][2] == '1' for i, k in pairs))
        group['complete'] = sum(c != '---' for c in labels[j::2])
    paired = list(zip(labels[::2], labels[1::2], strict=True))
    lost = [i for i, (a, b) in enumerate(paired) if a[2] == '1' and b[2] != '1']
    gained = [i for i, (a, b) in enumerate(paired) if a[2] != '1' and b[2] == '1']
    old, new = metrics.values()
    passed = (new['mover_pairs']['strict'] > old['mover_pairs']['strict'] and not lost
              and new['complete'] >= old['complete'] and new['gap']['strict'] > 0 and new['now']['negative_pass'] > 0)
    comparable = [(a, b) for a, b in paired if '---' not in (a, b)]
    return dict(metrics=metrics, lost=lost, gained=gained, comparable=len(comparable),
                switched=sum(a[0] != b[0] for a, b in comparable), passed=passed)


def inspect(tok, root, result_pin):
    rows = pinned(root/'plan.json', PLAN)['rows']
    result = pinned(root/'result.json', result_pin)
    if result['protocol']['plan'] != PLAN:
        raise ValueError('Different plan')
    check(rows)
    bodies, stages = [], []
    for key in 'abcd':
        batch = pinned(root/(key+'.json'), result['files'][key])['sequences']
        if len(batch) != 8:
            raise ValueError('Unexpected batch size')
        for seq in batch:
            part = split_output(tok, seq, True)
            if (tok.eos_token_id in seq[:-1] or len(seq) > 512 or (not part['ended'] and len(seq) != 512)
                    or part['status'] not in ('observed', 'unclosed') or (part['ended'] and not part['answer'])):
                raise ValueError('Invalid generation boundary')
            bodies.append(part['answer'] if part['ended'] else None)
            stages.append('complete' if part['ended'] else 'body' if part['answer'] else 'before')
    return rows, bodies, stages


if __name__ == '__main__':
    from scripts.deepseek_local_baseline import AutoTokenizer, MODEL
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('result')
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--answers', action='store_true')
    mode.add_argument('--review', type=Path)
    args = cli.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    rows, bodies, stages = inspect(tok, args.root, args.result)
    print(Counter(stages[::2]), Counter(stages[1::2]))
    if args.answers:
        for i, (row, body) in enumerate(zip(rows, bodies, strict=True)):
            if body:
                print(i, row['scenario'], row['question'].splitlines()[-1], body)
    else:
        review = json.loads(args.review.read_bytes())
        if review['result'] != args.result or [c != '---' for c in review['labels']] != list(map(bool, bodies)):
            raise ValueError('Review does not match completed outputs')
        print(json.dumps(grade(rows, review['labels']), indent=2))
