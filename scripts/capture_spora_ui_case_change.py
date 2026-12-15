"""Capture a new text-operation catalog, excluding both raw and role-bound repeats."""

import argparse
from pathlib import Path

import torch

from scripts import capture_spora_ui_roles as source


LABELS = ('大写', '小写')
RELATIVE = (
    ('还是刚才那种格式。', '请换另一种格式。'),
    ('别改动刚才的格式。', '别保留刚才的格式。'),
    ('换格式的要求取消，依旧用原先的。', '保留格式的要求取消，改用另一种。'),
    ('依旧用原先的，换格式的要求取消。', '改用另一种，保留格式的要求取消。'),
)
EXPLICIT = (
    ('全部转成大写。', '全部转成小写。'),
    ('两个选项中不要小写。', '两个选项中不要大写。'),
    ('小写的指示撤销，采用大写。', '大写的指示撤销，采用小写。'),
    ('采用大写，小写的指示撤销。', '采用小写，大写的指示撤销。'),
    ('把 AbC 变成 ABC。', '把 AbC 变成 abc。'),
    ('结果不能是 abc。', '结果不能是 ABC。'),
)


def cases():
    return source.audit.cases(RELATIVE, EXPLICIT)


def prompts():
    old = set()
    for name, rows in source.groups().items():
        labels = source.NEW if name == 'unseen' else source.single.LABELS
        for row in rows:
            old.add(row['question'])
            old.update(source.roles.prompts(labels, row['previous'], row['question']))
    result = {}
    for row in cases():
        q, p = row['question'], row['previous']
        pair = source.roles.prompts(LABELS, p, q)
        if (q in old or old.intersection(pair) or (q, p) in result
                or source.roles.prompts(LABELS[::-1], 1-p, q) != pair):
            raise ValueError('Invalid held-out role pair')
        result[q, p] = pair
    return result


def features(folder, capture=False):
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha

    pairs = prompts()
    texts = sorted({s for pair in pairs.values() for s in pair})
    path = folder / 'case.pt'
    if capture:
        if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
            raise ValueError('Unexpected backbone')
        folder.mkdir(exist_ok=False, parents=True)
        x = source.single.study.pooling.extract([dict(question=t) for t in texts])['weighted']
        with path.open('xb') as stream:
            torch.save(dict(prompts=texts, base=WEIGHT_SHA, x=x), stream)
    data = torch.load(path, map_location='cpu', weights_only=True)
    x = data['x']
    if (data['prompts'] != texts or data['base'] != WEIGHT_SHA or x.shape != (len(texts), 1536)
            or x.dtype != torch.float32 or not torch.isfinite(x).all()):
        raise ValueError('Invalid case features')
    lookup = dict(zip(texts, x, strict=True))
    return {q: torch.cat([lookup[t] for i in (0, 1) for t in pairs[q, i]]) for q, p in pairs if p == 0}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    print(len(features(parser.parse_args().folder, True)), 'new requests')
