"""Independent question checks and paired scores for the synthetic interval study."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from scripts.score_spora_receipt_sources import pinned
from spora.generation_trace import split_output

PLAN = '22a3d6554e70a6a2b9e52e1704855113d45bf42aa1b3f509edc28d43a4af47d7'
QUESTION = re.compile(
    r'(?:只有今天的名单。|本周完整记录：周一早上(.+?)和(.+?)都在甲组。周二(.+?)转到乙组，周三\3转回甲组。除此之外没有转组。)'
    r'今天是周五，甲组的课程是(.+?)和(.+?)。\n根据这些记录，(.+?)(今天在甲组吗？|从本周一早上到今天一直都在甲组吗？)')


def check(rows):
    names = {}
    if len(rows) != 24 or len({r['question'] for r in rows}) != 24:
        raise ValueError('Expected 24 distinct prompts')
    for i, row in enumerate(rows):
        match = QUESTION.fullmatch(row['question'])
        if not match:
            raise ValueError('Invalid question')
        old_a, old_b, mover, a, b, target, query = match.groups()
        case, offset = divmod(i, 12)
        pair = names.setdefault(case, (a, b))
        if a == b or pair != (a, b) or target != pair[offset//6]:
            raise ValueError('Changed names or target')
        moved = (None, 0, 1)[offset%6//2]
        if (mover != (None if moved is None else pair[moved])
                or (mover and (old_a, old_b) != pair)):
            raise ValueError('Unexpected transfer')
        interval = int(query.startswith('从'))
        if interval != offset%2:
            raise ValueError('Swapped time span')
        answer = 'Y'
        if interval:
            if mover is None:
                answer = 'U'
            elif target not in set(pair)-{mover}:
                answer = 'N'
        if row != dict(question=match[0], expected=answer, case=case, target=pair.index(target),
                       interval=interval, moved=moved):
            raise ValueError('Answer or metadata disagrees with prompt')
    if len(set(names[0]+names[1])) != 4:
        raise ValueError('Expected disjoint activities')


def grade(rows, codes):
    check(rows)
    groups, complete, correct, strict = {}, [], [], []
    for row, code in zip(rows, codes, strict=True):
        if code not in ('Y1', 'N1', 'U1', 'Y0', 'N0', 'U0', 'A0', '--'):
            raise ValueError('Invalid judgment')
        done = code != '--'
        hit = code[0] == row['expected']
        if code[1] == '1' and not hit:
            raise ValueError('Strict requires a correct answer')
        complete.append(done)
        correct.append(hit)
        strict.append(code[1] == '1')
        key = ('history' if row['moved'] is not None else 'snapshot') + ('_interval' if row['interval'] else '_now')
        entry = groups.setdefault(key, Counter())
        entry.update(n=1, complete=done, correct=hit, strict=strict[-1])
        entry[code[0]] += 1

    def pairs(indices):
        pairs = list(indices)
        return dict(n=len(pairs), **{k: sum(v[i] and v[j] for i, j in pairs) for k, v in
                                     [('complete', complete), ('correct', correct), ('strict', strict)]})
    starts = range(0, 24, 6)
    comparisons = dict(mover_interval=pairs((i+3, i+5) for i in starts),
                       mover_now=pairs((i+2, i+4) for i in starts),
                       span=pairs((i, i+1) for i in range(0, 24, 2)),
                       remove_interval=pairs((i+1, i+j) for i in starts for j in (3, 5)),
                       remove_now=pairs((i, i+j) for i in starts for j in (2, 4)))
    passed = comparisons['mover_interval']['strict'] == 4 and groups['snapshot_interval']['strict'] == 4
    return dict(groups=groups, pairs=comparisons, passed=passed)


def inspect(tok, root, result_pin):
    plan = pinned(root/'plan.json', PLAN)
    result = pinned(root/'result.json', result_pin)
    if result['protocol']['plan'] != PLAN:
        raise ValueError('Unexpected plan')
    check(plan['rows'])
    bodies, stages = [], []
    for key in 'abc':
        data = pinned(root/(key+'.json'), result['files'][key])
        if len(data['sequences']) != 8:
            raise ValueError('Wrong batch size')
        for seq in data['sequences']:
            part = split_output(tok, seq, True)
            if (tok.eos_token_id in seq[:-1] or len(seq) > 512 or (not part['ended'] and len(seq) != 512)
                    or part['status'] not in ('observed', 'unclosed') or (part['ended'] and not part['answer'])):
                raise ValueError('Invalid generation boundary')
            bodies.append(part['answer'] if part['ended'] else None)
            stages.append('complete' if part['ended'] else 'body' if part['answer'] else 'before')
    return plan['rows'], bodies, stages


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
    print(Counter(stages))
    if args.answers:
        for i, (row, body) in enumerate(zip(rows, bodies, strict=True)):
            if body:
                print(i, row['question'], body)
    else:
        review = json.loads(args.review.read_bytes())
        if review['result'] != args.result or [c != '--' for c in review['labels']] != list(map(bool, bodies)):
            raise ValueError('Review does not match completed outputs')
        print(json.dumps(grade(rows, review['labels']), indent=2))
