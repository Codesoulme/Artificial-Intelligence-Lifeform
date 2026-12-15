"""Capture identical literal and role-bound requests with the frozen DeepSeek backbone."""

import argparse
from pathlib import Path

import torch

from scripts import audit_spora_ui_scope as audit
from spora import research_ui_roles as roles


single = audit.single
NEW = ('求和', '平均值')
TRAIN = (
    ('请沿用刚才那一项。', '请切换到别的那一项。'),
    ('别切换，照原样。', '别照原样，切换吧。'),
    ('不要切换。', '不要保持原样。'),
    ('保留上次那项，换项的要求作废。', '换成另外一项，保留的要求作废。'),
)
DIRECT = (
    ('选择最小值。', '选择最大值。'),
    ('不选最大值。', '不选最小值。'),
    ('最大值作废，改用最小值。', '最小值作废，改用最大值。'),
    ('用最小值，不要最大值。', '用最大值，不要最小值。'),
)
TRANSFER = (
    ('仍按刚才那个选项来。', '改按另外的选项来。'),
    ('别把刚才的选项换掉。', '别把刚才的选项留下。'),
    ('切换的要求收回，按原先的办。', '照旧的要求收回，换一项办。'),
    ('按原先的办，切换的要求收回。', '换一项办，照旧的要求收回。'),
)
HELD = (
    ('这回请做求和。', '这回请算平均值。'),
    ('两项中排除平均值。', '两项中排除求和。'),
    ('不算平均值了，我选求和。', '不做求和了，我选平均值。'),
    ('我要的是求和，平均值算了。', '我要的是平均值，求和算了。'),
    ('把所有数加在一起。', '算一下这组数的均值。'),
    ('不要算均值。', '不要算总和。'),
)


def groups():
    rows = audit.cases
    sets = dict(practice=rows(TRAIN, DIRECT),
                prior=rows(single.TEST[:3], single.TEST[3:]),
                scope=rows(audit.challenge.RELATIVE, audit.challenge.ABSOLUTE),
                revisions=rows(audit.revisions.RELATIVE, audit.revisions.ABSOLUTE),
                unseen=rows(TRANSFER, HELD))
    seen = {q for _, q, _ in single.TRAIN}
    seen.update(r['question'] for part in single.study.groups().values() for r in part)
    for batch in sets.values():
        questions = {r['question'] for r in batch}
        if len(questions) * 2 != len(batch) or seen.intersection(questions):
            raise ValueError('Overlapping request groups')
        seen.update(questions)
    return sets


def features(folder, capture=False):
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha

    inputs = {}
    for group, rows in groups().items():
        labels = NEW if group == 'unseen' else single.LABELS
        for r in rows:
            q = r['question']
            if q not in inputs:
                inputs[q] = [s for p in (0, 1) for s in roles.prompts(labels, p, q)]
    texts = sorted({text for views in inputs.values() for text in views})
    path = folder / 'roles.pt'
    if capture:
        if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
            raise ValueError('Wrong backbone')
        folder.mkdir(parents=True, exist_ok=False)
        x = single.study.pooling.extract([dict(question=q) for q in texts])['weighted']
        with path.open('xb') as stream:
            torch.save(dict(base=WEIGHT_SHA, prompts=texts, values=x), stream)
    saved = torch.load(path, weights_only=True, map_location='cpu')
    x = saved['values']
    if (saved['base'] != WEIGHT_SHA or saved['prompts'] != texts or x.shape != (len(texts), 1536)
            or x.dtype != torch.float32 or not torch.isfinite(x).all()):
        raise ValueError('Invalid role capture')
    lookup = dict(zip(texts, x, strict=True))
    return {q: torch.cat([lookup[t] for t in views]) for q, views in inputs.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    print(len(features(parser.parse_args().folder, True)), 'requests')
