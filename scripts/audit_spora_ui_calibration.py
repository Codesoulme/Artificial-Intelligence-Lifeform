"""Estimate action bias on separate label-free requests and test fresh phrasings."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from scripts import audit_spora_ui_demonstrations as study


ANCHORS = ('请处理一下。', '我想看结果。', '帮我操作。', '现在开始吧。')
RELATIVE = (
    ('照刚刚的做法再跑一次。', '与刚刚的做法对调一下。'),
    ('不必改动上次的选项。', '不要再选上次那项。'),
)
DIRECT = {
    'letters': (('换成全大写的形式。', '换成全小写的形式。'),
                ('请给我 ABC。', '请给我 abc。'),
                ('排除结果 abc。', '排除结果 ABC。'),
                ('abc 不合适，ABC 才对。', 'ABC 不合适，abc 才对。')),
    'edges': (('把最左边那两位拿出来。', '把最右边那两位拿出来。'),
              ('只显示 58。', '只显示 31。'),
              ('不接受 31。', '不接受 58。'),
              ('58 才对，31 作废。', '31 才对，58 作废。')),
    'marks': (('将短横改成下划线。', '将斜杠改成下划线。'),
              ('请输出 A_B/C。', '请输出 A-B_C。'),
              ('排除 A-B_C 这种形式。', '排除 A_B/C 这种形式。'),
              ('A-B_C 有误，改用 A_B/C。', 'A_B/C 有误，改用 A-B_C。')),
}


def batches():
    previous = {r['question'] for rows in study.groups().values() for r in rows}
    previous.update(r['question'] for rows in study.previous.source.groups().values() for r in rows)
    sets = {}
    for name, pairs in DIRECT.items():
        rows = study.previous.source.audit.cases(RELATIVE, pairs)
        texts = {r['question'] for r in rows}
        if (len(texts)*2 != len(rows) or texts.intersection(ANCHORS)
                or previous.intersection(texts) or previous.intersection(ANCHORS)):
            raise ValueError('Shared calibration text')
        sets[name] = rows
    return sets


def adjust(raw, history, anchors):
    if (len(anchors) != 4 * len(ANCHORS) or len(raw) != 2 * len(history)
            or any(type(p) is not int or p not in (0, 1) for p in history)
            or any(type(x) is not float or not math.isfinite(x) or x > 0 for x in [*raw, *anchors])):
        raise ValueError('Malformed calibration scores')
    width = 2 * len(ANCHORS)
    offsets = [fmean(anchors[j] - anchors[j+1] for j in range(i, i+width, 2))
               for i in (0, width)]
    adjusted = []
    for i, p in enumerate(history):
        margin = raw[2*i] - raw[2*i+1] - offsets[p]
        # Preserve ties and ordering in the existing nonpositive score evaluator.
        adjusted.extend((min(margin, 0.), min(-margin, 0.)))
    return adjusted, offsets


def run(folder, verify):
    from scripts.deepseek_local_baseline import sha

    study.run(folder, verify=True)
    examples = study.observations.replay(folder)
    probes = [dict(previous=p, question=q) for p in (0, 1) for q in ANCHORS]
    sets = batches()
    inputs = [pair for name, rows in sets.items() for mode in study.MODES
              for row in probes + rows for pair in study.prompts(name, row, mode, examples)]
    path = folder / 'calibration.json'
    if verify:
        scores = json.loads(path.read_bytes())['scores']
    else:
        if path.exists():
            raise FileExistsError(path)
        scores = study.channel.collect(inputs)
    if len(scores) != len(inputs) or study.observations.replay(folder) != examples:
        raise ValueError('Incomplete scores or invalid evidence')
    pos = 0
    results = {}
    for name, rows in sets.items():
        results[name] = {}
        for mode in study.MODES:
            anchors = scores[pos:pos+2*len(probes)]
            pos += len(anchors)
            raw = scores[pos:pos+2*len(rows)]
            pos += len(raw)
            corrected, offsets = adjust(raw, [r['previous'] for r in rows], anchors)
            base = study.evaluate(name, rows, raw)
            calibrated = study.evaluate(name, rows, corrected)
            results[name][mode] = dict(offsets=offsets, base=base, calibrated=calibrated)
            print(name, mode, [(r['exact'], r['both'], r['blocks']) for r in (base, calibrated)])
    report = dict(format='spora-ui-calibration-v1', synthetic=True, scores=scores, results=results,
                  previous=sha(folder / 'likelihoods.json'), script=sha(Path(__file__)),
                  inputs=study.previous.source.single.feedback.fingerprint(inputs))
    if verify:
        if report != json.loads(path.read_bytes()):
            raise ValueError('Calibration replay mismatch')
    else:
        with path.open('xb') as stream:
            stream.write(study.observations.demo.canonical_payload(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.folder, args.verify)
