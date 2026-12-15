"""Hold out complete requests with and without a dependency on the previous choice."""

import argparse
from pathlib import Path

import torch

from scripts import audit_spora_ui_single_feedback as single


RELATIVE = (
    ('请重复上一种处理方式。', '请用上一种以外的处理方式。'),
    ('不用动，原来的就很好。', '原来的不行，试另一项吧。'),
    ('这一回照着上回做。', '这一回把上回的选择反过来。'),
    ('不必切换选项。', '不必保留原先那个，切换选项。'),
    ('我刚刚让你换，现在又不想换了。', '我刚刚让你别换，现在换吧。'),
    ('另一个先算了，用原来的。', '原来的先算了，用另一个。'),
)
ABSOLUTE = (
    ('取这组数据的最小值。', '取这组数据的最大值。'),
    ('数值最低的是哪一个？', '数值最高的是哪一个？'),
    ('给我排在最底端的数值。', '给我排在最顶端的数值。'),
    ('不要最大的，我要最小的。', '不要最小的，我要最大的。'),
    ('之前要求取最高的那句不算，改取最低的。', '之前要求取最低的那句不算，改取最高的。'),
    ('上次选了什么无所谓，这回找最小值。', '上次选了什么无所谓，这回找最大值。'),
)


def texts(questions=None):
    if questions is None:
        questions = [q for pair in RELATIVE + ABSOLUTE for q in pair]
    previous = set(single.QUESTIONS)
    previous.update(r['question'] for rows in single.study.groups().values() for r in rows)
    if len(set(questions)) != len(questions) or previous.intersection(questions):
        raise ValueError('Overlapping scope challenge')
    return questions


def features(folder, capture=False, *, questions=None):
    from scripts.deepseek_local_baseline import WEIGHT_SHA, MODEL, sha

    questions = texts(questions)
    prompts = ['操作：最小值、最大值。\n请求：' + q for q in questions]
    path = folder / 'scope.pt'
    if capture:
        if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
            raise ValueError('Wrong backbone')
        folder.mkdir(parents=True, exist_ok=False)
        values = single.study.pooling.extract([dict(question=p) for p in prompts])['weighted']
        with path.open('xb') as stream:
            torch.save(dict(base=WEIGHT_SHA, prompts=prompts, values=values), stream)
    data = torch.load(path, weights_only=True, map_location='cpu')
    values = data['values']
    if (data['base'] != WEIGHT_SHA or data['prompts'] != prompts or values.shape != (len(prompts), 1536)
            or values.dtype != torch.float32 or not torch.isfinite(values).all()):
        raise ValueError('Stale scope features')
    return dict(zip(questions, values, strict=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    print(len(features(parser.parse_args().folder, True)), 'held-out requests')
