"""Apply a fixed weighted layout readout to a separate catalog and untrained phrasings."""

import argparse
import json
from pathlib import Path

import torch

from scripts import audit_spora_ui_layout_pooling as pooling


audit = pooling.audit
pilot = audit.pilot
LABELS = ('向左旋转', '向右旋转', '水平翻转', '垂直翻转')
NAMES = ('逆时针转一下', '顺时针转一下', '左右镜像', '上下镜像')


def dataset():
    rows = []
    for split, names in [('explicit', LABELS), ('natural', NAMES)]:
        for prompts in [('请把两个按钮排在同一行，依次为{}和{}。', '请把两个按钮排在同一列，依次为{}和{}。'),
                        ('左手边放{}这个键，右手边放{}那个键。', '上半部放{}这个键，下半部放{}那个键。')]:
            for i, j in ((0, 3), (3, 0), (1, 2), (2, 1)):
                for mode, prompt in zip(('row', 'col'), prompts, strict=True):
                    rows.append(dict(split=split, labels=list(LABELS), layout=mode,
                                     selected=[LABELS[i], LABELS[j]], question=prompt.format(names[i], names[j])))
    for label in LABELS:
        for prompt in ('我想知道左边的{}有什么用，不用加按钮。', '上一行提到的{}是什么意思？用一句话说。'):
            rows.append(dict(split='text', labels=list(LABELS), layout='text', selected=[],
                             question=prompt.format(label)))
    earlier = pilot.dataset() + audit.capture.dataset()
    if len({r['question'] for r in rows + earlier}) != len(rows + earlier):
        raise ValueError('Duplicate transfer question')
    return rows


def run(source, folder, out, verify):
    from scripts.deepseek_local_baseline import WEIGHT_SHA

    pooling.run(source, folder, folder / 'pooling', verify=True)
    weights = folder / 'pooling' / 'heads.pt'
    head = torch.load(weights, weights_only=True, map_location='cpu')['weighted']
    history, old_x = pilot.load(source)
    parent = pilot.train(history, old_x, [])
    rows = dataset()
    path = out / 'transfer.pt'
    if not verify:
        out.mkdir(parents=True, exist_ok=False)
        x, base = pilot.capture(rows)
        vectors = pooling.extract(rows)['weighted']
        torch.save(dict(x=x, vectors=vectors, **audit.capture.metadata(rows, base)), path)
    data = torch.load(path, weights_only=True, map_location='cpu')
    x, vectors = data.pop('x'), data.pop('vectors')
    if (data != audit.capture.metadata(rows, WEIGHT_SHA) or x.shape != (len(rows), 5, 1536)
            or vectors.shape != (len(rows), 1536) or not torch.isfinite(vectors).all()):
        raise ValueError('Stale transfer features')
    before, _ = pilot.score(rows, x, parent)
    after = [audit.apply_direction(p, v[None], head) for p, v in zip(before, vectors, strict=True)]
    results = {}
    for name, predictions in [('parent', before), ('weighted', after)]:
        results[name] = dict(summary=audit.summarize(rows, predictions, before),
                             pairs=audit.pairs(rows[:32], predictions[:32]),
                             predictions=pilot.fingerprint(predictions))
    report = dict(format='spora-ui-layout-transfer-v1', synthetic=True, results=results,
                  weights=audit.digest(weights), features=audit.digest(path), script=audit.digest(Path(__file__)),
                  pooling=audit.digest(folder / 'pooling' / 'result.json'))
    result = out / 'result.json'
    if verify:
        if json.loads(result.read_bytes()) != report:
            raise ValueError('Transfer mismatch')
    else:
        result.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('Transfer', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.source, args.folder, args.out, args.verify)
