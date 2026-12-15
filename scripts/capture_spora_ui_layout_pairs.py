"""Collect isolated layout pairs with two held-out control catalogs."""

import argparse
from pathlib import Path

import torch

from scripts import audit_spora_ui_pointers as pilot


TRAIN = (
    ('把{}和{}排成一行。', '把{}和{}排成一列。'),
    ('左侧用{}，右侧用{}。', '上方用{}，下方用{}。'),
    ('请横向摆放{}和{}两个按钮。', '请纵向摆放{}和{}两个按钮。'),
)
TEST = (
    ('同一行里从左到右依次是{}、{}。', '同一列里从上到下依次是{}、{}。'),
    ('两个键，{}靠左，{}靠右。', '两个键，{}靠上，{}靠下。'),
)
HELD_OUT = (
    (('加速', '减速', '快进', '快退'), ('播快些', '播慢些', '往后跳一段', '往回跳一段')),
    (('增大字号', '减小字号', '加粗', '斜体'), ('字大一点', '字小一点', '让字变粗', '把字倾斜')),
)


def dataset():
    rows = []

    def pair(split, labels, names, order, template):
        selected = [labels[i] for i in order]
        for layout, prompt in zip(('row', 'col'), template, strict=True):
            rows.append(dict(split=split, labels=list(labels), selected=selected.copy(), layout=layout,
                             question=prompt.format(*(names[i] for i in order))))

    for labels in pilot.BASE:
        for template in TRAIN:
            for order in ((0, 2), (3, 1)):
                pair('practice', labels, labels, order, template)
    for labels, synonyms in HELD_OUT:
        for split, names in (('explicit', labels), ('natural', synonyms)):
            for template in TEST:
                for order in ((0, 2), (2, 0), (1, 3), (3, 1)):
                    pair(split, labels, names, order, template)
        for a, b in ((0, 2), (1, 3)):
            for template in ('左右两个键分别写着{}和{}，它们有什么区别？只解释。',
                             '上面是{}，下面是{}，只用文字讲讲这两个名称的意思。'):
                rows.append(dict(split='text', labels=list(labels), selected=[], layout='text',
                                 question=template.format(labels[a], labels[b])))
    questions = [r['question'] for r in rows + pilot.dataset()]
    if len(set(questions)) != len(questions):
        raise ValueError('Repeated question')
    return rows


def metadata(rows, base):
    return dict(base=base, cases=pilot.fingerprint(rows),
                prompts=pilot.fingerprint([list(pilot.prompts(r)) for r in rows]))


def load(path):
    from scripts.deepseek_local_baseline import WEIGHT_SHA

    rows = dataset()
    data = torch.load(path, weights_only=True, map_location='cpu')
    x = data.pop('features')
    if (data != metadata(rows, WEIGHT_SHA) or x.shape != (len(rows), 5, 1536)
            or x.dtype != torch.float32 or not torch.isfinite(x).all()):
        raise ValueError('Incorrect layout capture')
    return rows, x


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    folder = parser.parse_args().folder
    folder.mkdir(parents=True, exist_ok=False)
    rows = dataset()
    features, base = pilot.capture(rows)
    torch.save(dict(features=features, **metadata(rows, base)), folder / 'layout.pt')
