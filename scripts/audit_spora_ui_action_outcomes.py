"""Judge each observed effect in isolation; reverse yes/no codes to measure bias."""

import argparse
import json
from pathlib import Path

import torch

from scripts import audit_spora_ui_action_choice as choice


recall = choice.recall
audit = recall.audit
EXTRA = (
    ('小数在前，大数在后', '大数在前，小数在后', '只保留严格大于零的项', '只保留严格小于零的项'),
    ('从最低值开始往上排', '从最高值开始往下排', '删掉非正数', '删掉非负数'),
    ('低的打头，高的收尾', '高的打头，低的收尾', '只留下正的那些', '只留下负的那些'),
    ('排成由小变大的顺序', '排成由大变小的顺序', '零和负值统统去掉', '零和正值统统去掉'),
)


def displays(evidence):
    stage = evidence['stages']['learned']
    samples = recall.observations(evidence['journal'])
    index = recall.memory.ActionMemory(choice.LABELS, samples, stage['active'])
    references = choice.options(index)['combined']
    effects = {}
    for entry in evidence['journal']:
        body = entry['body']
        if body['case'] not in stage['active']:
            continue
        for label, record in zip(body['target']['selected'], body['records'], strict=True):
            if effects.setdefault(label, record['result']) != record['result']:
                raise ValueError('Conflicting observed results')
    values = recall.spoken.experiment.VALUES
    actual = tuple(f'输入{values}，输出{effects[label]}' for label in choice.LABELS)
    return dict(description=references, outcome=actual,
                both=tuple(f'{x}。{y}' for x, y in zip(references, actual, strict=True)))


def prompts(items, options):
    for item in ['N/A', *items]:
        for candidate in options:
            for answers in ('A. 符合\nB. 不符合', 'A. 不符合\nB. 符合'):
                yield f'要求：{item}。\n操作：{candidate}。\n操作符合要求吗？\n{answers}\n只答A或B。'


def rank(raw, calibrated):
    if raw.ndim != 4 or raw.shape[1:] != (4, 2, 4) or not torch.isfinite(raw).all():
        raise ValueError('Invalid single-action judgments')
    scores = raw[..., 0] - raw[..., 1]
    scores[:, :, 1] *= -1
    margins = scores[1:] - scores[:1] if calibrated else scores[1:]
    means = margins.mean(2)
    labels = [int(v.argmax()) if (v == v.max()).sum() == 1 else None for v in means]
    stable = [bool(k is not None and (row.argmax(0) == k).all()
                   and ((row == row.amax(0)).sum(0) == 1).all())
              for row, k in zip(margins, labels, strict=True)]
    return labels, stable


def run(source, spoken_dir, folder, verify):
    choice.run(source, spoken_dir, folder, verify=True)
    evidence = json.loads((spoken_dir / 'feedback' / 'evidence.json').read_bytes())
    items = choice.cases() + [q for group in EXTRA for q in group]
    if len(set(items)) != len(items):
        raise ValueError('Repeated outcome question')
    variants = displays(evidence)
    texts = [t for options in variants.values() for t in prompts(items, options)]
    path = folder / 'outcomes.json'
    if verify:
        saved = json.loads(path.read_bytes())
        scores = saved['scores']
    else:
        if path.exists():
            raise FileExistsError(path)
        scores = choice.collect(texts)
    batches = torch.tensor(scores, dtype=torch.double).reshape(len(variants), len(items)+1, 4, 2, 4)
    results = {}
    for name, batch in zip(variants, batches, strict=True):
        for calibrated in (False, True):
            labels, stable = rank(batch, calibrated)
            key = name + ('_calibrated' if calibrated else '')
            summary = choice.summarize(labels[:32], stable[:32])
            summary.append(choice.summarize(labels[16:], stable[16:])[-1])
            results[key] = dict(labels=labels, stable=stable, summary=summary)
            print(key, summary)
    report = dict(format='spora-ui-action-outcomes-v1', synthetic=True, scores=scores, results=results,
                  prompts=choice.pilot.fingerprint(texts), script=audit.digest(Path(__file__)),
                  source=audit.digest(folder / 'choice.json'))
    if verify:
        if report != saved:
            raise ValueError('Outcome replay mismatch')
    else:
        with path.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'spoken_dir', 'folder'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.source, args.spoken_dir, args.folder, args.verify)
