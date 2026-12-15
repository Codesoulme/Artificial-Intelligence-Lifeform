"""Collect matched text, controls and mixed requests without passing targets to DeepSeek."""

import argparse
from pathlib import Path

import torch

from scripts import audit_spora_ui_layout_pooling as pooling


pilot = pooling.pilot
MODES = ('text', 'controls', 'mixed')
TRAIN = (
    ('左右两个按钮分别是{}和{}。', '上下两个按钮分别是{}和{}。'),
    ('横向是{}、{}。', '纵向是{}、{}。'),
)
TRAIN_SUFFIX = (
    ('只用文字说说区别，不要生成按钮。', '只给操作按钮，不需要说明。', '先解释区别，同时给出可用按钮。'),
    ('这两项各是什么意思？不用界面。', '帮我做出这两个键，省略介绍。', '告诉我各自做什么，并让我能直接点。'),
)
TEST = (
    ('左手边是{}，右手边是{}。', '上面放{}，下面放{}。'),
    ('同一行依次排{}、{}。', '同一列依次排{}、{}。'),
)
TEST_SUFFIX = (
    ('别放控件，给我讲清楚用途就行。', '做成可点击的，别附加文字。', '除了两个操作入口，再讲讲各自的用途。'),
    ('我只想知道它们分别能做什么，不必动手做。', '我只要能按的两个键。', '我要能按的两个键，也想知道它们分别能做什么。'),
)
NAMES = ('小的排到最前面', '大的排到最前面', '留下比零大的数', '留下比零小的数')


def dataset():
    rows = []

    def add(split, labels, names, prompts, endings):
        for pair, suffixes in zip(prompts, endings, strict=True):
            for i, j in ((0, 2), (2, 0), (1, 3), (3, 1)):
                for layout, pattern in zip(('row', 'col'), pair, strict=True):
                    stem = pattern.format(names[i], names[j])
                    for mode, suffix in zip(MODES, suffixes, strict=True):
                        rows.append(dict(split=split, question=stem + suffix, labels=list(labels),
                                         mode=mode, layout=layout if mode != 'text' else 'text',
                                         selected=[] if mode == 'text' else [labels[i], labels[j]]))

    for labels in pilot.BASE:
        add('train', labels, labels, TRAIN, TRAIN_SUFFIX)
    add('explicit', pilot.SQL, pilot.SQL, TEST, TEST_SUFFIX)
    add('natural', pilot.SQL, NAMES, TEST, TEST_SUFFIX)
    if len({r['question'] for r in rows}) != len(rows):
        raise ValueError('Repeated request')
    return rows


def run(folder, kind):
    from scripts.deepseek_local_baseline import MODEL, sha, WEIGHT_SHA

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (kind + '.pt')
    if path.exists():
        raise FileExistsError(path)
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Unexpected backbone')
    rows = dataset()
    if kind == 'requests':
        features = pooling.extract(rows)
    else:
        rows = [r for r in rows if r['split'] != 'train']
        features, _ = pilot.capture(rows)
    data = dict(features=features, **pooling.capture.metadata(rows, WEIGHT_SHA))
    with path.open('xb') as stream:
        torch.save(data, stream)
    print(kind, len(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('kind', choices=('requests', 'controls'))
    args = parser.parse_args()
    run(args.folder, args.kind)
