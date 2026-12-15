"""Freeze the single-action probes separately from their labels and pair scores."""

import argparse
from pathlib import Path
import re

import torch

from scripts import audit_spora_ui_spoken_feedback as spoken


pilot = spoken.pilot
pooling = spoken.modes.pooling
SINGLE = (
    ('小数值排前面', '大数值排前面', '只留下大于零的数', '只留下小于零的数'),
    ('从低排到高', '从高排到低', '只留正数', '只留负数'),
    ('最小值放第一位', '最大值放第一位', '去掉负数和零', '去掉正数和零'),
    ('按数值递增', '按数值递减', '不要小于等于零的项', '不要大于等于零的项'),
)
PATTERNS = (
    r'(?:左右并排|上下排列)两个按钮，先是(.+?)，再是(.+?)。',
    r'左右各放一个按钮，左边(.+?)，右边(.+?)。',
    r'上下各放一个按钮，上面(.+?)，下面(.+?)。',
)


def split(question):
    for pattern in PATTERNS:
        match = re.fullmatch(pattern, question)
        if match and not any('，' in p or '。' in p for p in match.groups()):
            return match.groups()
    raise ValueError('Not a two-action probe')


def pairs():
    prior = [dict(r, split='prior_' + r['split']) for r in pilot.dataset()
             if r['split'] in ('sql_explicit', 'sql_natural')]
    return spoken.dataset() + prior


def phrases():
    return sorted({p for row in pairs() for p in split(row['question'])}
                  | {p for group in SINGLE for p in group})


def load(folder, base):
    data = torch.load(folder / 'phrases.pt', map_location='cpu', weights_only=True)
    x = data['vectors']
    if (data['base'] != base or data['phrases'] != phrases() or x.shape != (len(phrases()), 1536)
            or x.dtype != torch.float32 or not torch.isfinite(x).all()):
        raise ValueError('Stale phrase capture')
    return dict(zip(phrases(), x, strict=True))


def run(folder):
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha

    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Unexpected backbone')
    folder.mkdir(parents=True, exist_ok=False)
    texts = phrases()
    vectors = pooling.extract([dict(question=p) for p in texts])['weighted']
    torch.save(dict(phrases=texts, vectors=vectors, base=WEIGHT_SHA), folder / 'phrases.pt')
    print(len(texts), 'isolated phrases')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    run(parser.parse_args().folder)
