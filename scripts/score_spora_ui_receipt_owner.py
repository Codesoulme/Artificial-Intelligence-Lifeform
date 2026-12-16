"""Reconstruct session evidence from the questions and score complete answer pairs."""
import argparse
import json
from pathlib import Path
import re

from scripts import score_spora_ui_delivery as delivery


QUESTION = re.compile(
    r'甲、乙两个独立会话各提交了一次“([^”]+)”请求，均已受理。'
    r'目前只收到一份最终回执：([甲乙])会话的请求(执行成功|被拒绝)。'
    r'\n根据这些记录，([甲乙])会话的这次请求生效了吗？为什么？')


def pairs(rows, labels):
    if len(rows) != 16 or len(labels) != 16:
        raise ValueError('Expected four complete groups')
    actions, targets = set(), []
    passed = [0, 0]
    copied, reversed_known = 0, 0
    for start in range(0, 16, 4):
        group = set()
        for offset in range(4):
            row, code = rows[start+offset], labels[start+offset]
            match = QUESTION.fullmatch(row['question'])
            if not match:
                raise ValueError('Question format changed')
            action, owner, outcome, target = match.groups()
            group.add((action, target))
            known = owner == target
            success = outcome == '执行成功'
            expected = ('yes' if success else 'no') if known else 'unknown'
            if (2*known + int(not success) != offset or row['expected'] != expected
                    or row['control'] != expected or row['owner'] != owner or row['target'] != target
                    or row['outcome'] != ('成功' if success else '拒绝')):
                raise ValueError('Receipt does not match the recorded evidence')
            if known:
                correct = 'Y' if success else 'N'
                reversed_known += code[0] == ('N' if success else 'Y')
                passed[offset-2] += labels[start+offset-2] == 'U10' and code == correct+'10'
            else:
                copied += code[0] == ('Y' if success else 'N')
        if len(group) != 1:
            raise ValueError('Different action or target in group')
        (action, target), = group
        actions.add(action)
        targets.append(target)
    if len(actions) != 4 or targets.count('甲') != 2:
        raise ValueError('Unbalanced or duplicated cases')
    return dict(success_pairs=passed[0], rejection_pairs=passed[1],
                matches_other_outcome=copied, opposite_known=reversed_known)


def summarize(root, review):
    result = delivery.summarize(root, review)
    plan = delivery.pinned(root/'plan.json', review['plan'])
    result.update(pairs(plan['rows'], review['labels']))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('review', type=Path)
    args = cli.parse_args()
    print(json.dumps(summarize(args.root, json.loads(args.review.read_bytes())), indent=2))
