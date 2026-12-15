"""Compare frozen action-channel scores with verified, nondiagnostic or absent examples."""

import argparse
import json
import math
from pathlib import Path

from scripts import audit_spora_ui_action_channel as channel
from scripts import capture_spora_ui_case_change as previous
from scripts import check_spora_ui_choice_bias as bias
from scripts import collect_spora_ui_demonstrations as observations


MODES = ('bare', 'neutral', 'observed')
TASKS = {
    'letters': ('AbC', ('ABC', 'abc')),
    'edges': ('5831', ('58', '31')),
    'marks': ('A-B/C', ('A_B/C', 'A-B_C')),
}
REQUESTS = {
    'edges': (
        (('和上次截取的位置一致。', '换到另一端截取。'),
         ('别换截取位置。', '别沿用刚才的位置。')),
        (('取开头两位。', '取末尾两位。'),
         ('不要取末尾两位。', '不要取开头两位。'),
         ('我希望得到 58。', '我希望得到 31。'),
         ('请别给我 31。', '请别给我 58。'),
         ('保留 58，舍弃 31。', '保留 31，舍弃 58。'),
         ('舍弃 31，保留 58。', '舍弃 58，保留 31。')),
    ),
    'marks': (
        (('还是处理和刚才相同的符号。', '这回处理另一种符号。'),
         ('别改换处理对象。', '别再处理上回那个符号。')),
        (('替换横线。', '替换斜线。'),
         ('别替换斜线。', '别替换横线。'),
         ('最终应该变成 A_B/C。', '最终应该变成 A-B_C。'),
         ('我不想看到 A-B_C。', '我不想看到 A_B/C。'),
         ('改为 A_B/C，放弃 A-B_C。', '改为 A-B_C，放弃 A_B/C。'),
         ('放弃 A-B_C，改为 A_B/C。', '放弃 A_B/C，改为 A-B_C。')),
    ),
}


def groups():
    result = {'letters': previous.cases()}
    seen = {r['question'] for rows in previous.source.groups().values() for r in rows}
    seen.update(r['question'] for r in result['letters'])
    for name, (relative, direct) in REQUESTS.items():
        rows = previous.source.audit.cases(relative, direct)
        new = {r['question'] for r in rows}
        if len(new) * 2 != len(rows) or new.intersection(seen):
            raise ValueError('Unexpected overlap')
        seen.update(new)
        result[name] = rows
    return result


def prompts(name, row, mode, examples):
    labels = observations.CATALOGS[name][0]
    if mode not in MODES:
        raise ValueError('Invalid comparison')
    for i, label in enumerate(labels):
        prefix = f'上次操作：{labels[row["previous"]]}。\n本次操作：{label}。\n'
        if mode != 'bare':
            sample = examples[name][mode][i]
            if sample.catalog != name or sample.label != label or sample.source == TASKS[name][0]:
                raise ValueError('Wrong example or repeated probe input')
            prefix += f'该操作过去的输入：{sample.source}，输出：{sample.result}。\n'
        yield prefix + f'本次输入：{TASKS[name][0]}。\n用户的说法：', row['question']


def evaluate(name, rows, scores):
    outcomes = []
    if len(scores) != 2 * len(rows) or any(type(x) is not float or not math.isfinite(x) or x > 0
                                             for x in scores):
        raise ValueError('Invalid likelihoods')
    source, expected = TASKS[name]
    for j, row in enumerate(rows):
        left, right = scores[2*j:2*j+2]
        index = 0 if left > right else 1 if left < right else None
        value = None if index is None else observations.execute(name, index, source)
        outcomes.append(dict(choice=index, correct=value == expected[row['expected']]))
    counts = bias.profile(rows, outcomes)
    counts['blocks'] = [sum(r['correct'] for r in outcomes[i:i+4]) for i in range(0, len(rows), 4)]
    counts['rows'] = outcomes
    return counts


def run(folder, verify):
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha

    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Unexpected backbone')
    sets = groups()
    examples = observations.replay(folder)
    pairs = [pair for name, rows in sets.items() for mode in MODES for row in rows
             for pair in prompts(name, row, mode, examples)]
    path = folder / 'likelihoods.json'
    if verify:
        raw = json.loads(path.read_bytes())['scores']
    else:
        if path.exists():
            raise FileExistsError(path)
        raw = channel.collect(pairs)
    if len(raw) != len(pairs) or observations.replay(folder) != examples:
        raise ValueError('Changed evidence or incomplete score block')
    files = [Path(p) for p in (__file__, observations.__file__, observations.examples.__file__,
                               channel.__file__, previous.__file__, bias.__file__)]
    files.extend(folder / (stem + '.json') for stem in ('examples', 'observed', 'withdrawn', 'neutral'))
    results = {}
    pos = 0
    for name, rows in sets.items():
        results[name] = {}
        for mode in MODES:
            counts = evaluate(name, rows, raw[pos:pos+2*len(rows)])
            pos += 2*len(rows)
            results[name][mode] = counts
            print(name, mode, counts['exact'], counts['both'], counts['blocks'], counts['policies'])
    report = dict(format='spora-ui-examples-v1', synthetic=True, scores=raw, results=results,
                  backbone=WEIGHT_SHA, files={f.name: sha(f) for f in files},
                  inputs=previous.source.single.feedback.fingerprint(pairs))
    if verify:
        if json.loads(path.read_bytes()) != report:
            raise ValueError('Demonstration replay mismatch')
    else:
        with path.open('xb') as stream:
            stream.write(observations.demo.canonical_payload(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.folder, args.verify)
