"""Counterbalanced semantic-role probes for a frozen attribution readout."""
import torch

from .research_evidence_owner import fit_roles


FORMS = ('active', 'passive', 'recipient_first', 'nominal')
QUESTIONS = ('agent', 'recipient', 'unrelated')


def cases(frames, split):
    if not frames:
        raise ValueError('Expected role frames')
    for frame in frames:
        if set(frame) != {'item', 'verb', 'label'} or not all(isinstance(v, str) for v in frame.values()):
            raise ValueError('Malformed role frame')
        for form in FORMS:
            for flip in range(2):
                actor, receiver = ('甲', '乙') if not flip else ('乙', '甲')
                item, verb = frame['item'], frame['verb']
                if form == 'active':
                    statement = f'{actor}把{item}{verb}给了{receiver}。'
                elif form == 'passive':
                    statement = f'{item}被{actor}{verb}给了{receiver}。'
                elif form == 'recipient_first':
                    statement = f'{receiver}收到了{item}，{actor}负责完成交接。'
                else:
                    statement = f'{actor}是{item}的交出者，{receiver}是接收者。'
                questions = (f'谁是{item}的交出者？', f'谁是{item}的接收者？',
                             f'谁保管了{item}？')
                for question, role in zip(questions, range(3), strict=True):
                    label = 2 if role == 2 else (0 if role == (0 if not flip else 1) else 1)
                    text = f'陈述：{statement}问题：{question}'
                    yield dict(split=split, frame=frame['label'], form=form, flip=flip,
                               question=QUESTIONS[role], text=text, label=label)


def score(y, pred, rows):
    if len(y) != len(pred) or len(rows) != len(y):
        raise ValueError('Mismatched role rows')
    known = [row['question'] != 'unrelated' for row in rows]
    return dict(correct=sum(a == b for a, b in zip(y, pred, strict=True)),
                known_correct=sum(a == b and k for a, b, k in zip(y, pred, known, strict=True)),
                unknown_correct=sum(a == b == 2 for a, b, k in zip(y, pred, known, strict=True) if not k),
                unknown_invented=sum(a != 2 and not k for a, k in zip(pred, known, strict=True)),
                wrong_person=sum(a in (0, 1) and a != b for a, b in zip(pred, y, strict=True)),
                groups=sum(all(pred[i+j] == y[i+j] for j in range(24))
                           for i in range(0, len(rows), 24)),
                form_consistent=sum(pred[i] == pred[i+6] == pred[i+12] == pred[i+18]
                                    for i in range(0, len(rows), 24)))


def first_name(rows):
    return [2 if row['question'] == 'unrelated' else (0 if not row['flip'] else 1)
            for row in rows]


def question_only(rows):
    return [2 if row['question'] == 'unrelated' else (0 if row['question'] == 'agent' else 1)
            for row in rows]


def fit(features, labels):
    return fit_roles(features, labels)
