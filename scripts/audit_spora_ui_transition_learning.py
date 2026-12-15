"""Learn two conditional action scores from paired, confirmed synthetic transitions."""

import argparse
import json
from pathlib import Path

import torch

from scripts import audit_spora_ui_layout_pooling as pooling
from scripts import verify_spora_ui_continuation as replay


audit = replay.audit
digest = audit.digest
fingerprint = pooling.pilot.fingerprint

PRACTICE = (
    ('保持不变。', '换一个。'),
    ('再按一次刚才那个。', '试试另外那个。'),
    ('沿用原来的选择。', '改用相反的选择。'),
    ('跟上回一样。', '跟上回反着来。'),
    ('先不动了，还是原先的。', '不要沿用原先的，切换一下。'),
    ('刚才让你改，现在决定不换了。', '刚才让你保持，现在决定换了。'),
)
DIRECT = {
    'AB': (('就用升序。', '就用降序。'), ('从小到大排。', '从大到小排。'),
           ('大的排在后面。', '小的排在后面。'), ('不要降序，要升序。', '不要升序，要降序。'),
           ('最小的排第一。', '最大的排第一。'), ('把小的放前头。', '把大的放前头。')),
    'CD': (('只看正数。', '只看负数。'), ('只留下大于零的数。', '只留下小于零的数。'),
           ('去掉负数和零。', '去掉正数和零。'), ('不要负数，只看正数。', '不要正数，只看负数。'),
           ('筛出正值。', '筛出负值。'), ('保留所有正的。', '保留所有负的。')),
}
HELD = (
    ('再来一遍，不用做任何调整。', '换到另一个选项去吧。'),
    ('这回和上一回用同样的方法。', '这回和上一回用不同的方法。'),
    ('先前让你换的那句作废，继续原样。', '先前让你照旧的那句作废，换另一项。'),
)
EXPLICIT = {
    'AB': (('让最小值打头。', '让最大值打头。'), ('按数值递增。', '按数值递减。'),
           ('别让最大的排在开头，最小的先。', '别让最小的排在开头，最大的先。')),
    'CD': (('非正的都过滤掉。', '非负的都过滤掉。'), ('比零大的才留下。', '比零小的才留下。'),
           ('之前说的负数算了，留下正数。', '之前说的正数算了，留下负数。')),
}


def dataset(relative, direct):
    rows = []
    for codes in audit.CATALOGS:
        for kind, pairs in [('relative', relative), ('absolute', direct[codes])]:
            for pair in pairs:
                for old in range(2):
                    for j, question in enumerate(pair):
                        rows.append(dict(group=kind, codes=codes, previous=codes[old], question=question,
                                         expected=codes[old ^ j if kind == 'relative' else j]))
    return rows


def groups():
    parts = dict(practice=dataset(PRACTICE, DIRECT), prior=list(audit.cases()), held=dataset(HELD, EXPLICIT))
    seen = set()
    for rows in parts.values():
        texts = {r['question'] for r in rows}
        if seen.intersection(texts):
            raise ValueError('Leaked follow-up')
        seen.update(texts)
    return parts


def inputs(row):
    names = '、'.join(audit.ui.CATALOG[c][0] for c in row['codes'])
    return f'操作：{names}。\n请求：' + row['question']


def confirm(folder):
    rows = groups()['practice']
    replay.execute(folder, folder / 'confirmed', rows, dict(confirmed=[r['expected'] for r in rows]),
                   False, source=fingerprint(rows))


def capture(folder):
    from scripts.deepseek_local_baseline import WEIGHT_SHA, MODEL, sha

    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Wrong backbone')
    texts = sorted({inputs(r) for rows in groups().values() for r in rows})
    vectors = pooling.extract([dict(question=t) for t in texts])['weighted']
    with (folder / 'transitions.pt').open('xb') as stream:
        torch.save(dict(base=WEIGHT_SHA, texts=texts, features=vectors), stream)


def labels(folder, rows):
    path = folder / 'confirmed'
    report = json.loads((path / 'report.json').read_bytes())
    observed = []
    for i, r in enumerate(rows):
        output = report['records'][f'confirmed-{i}']['output']
        matches = [code for code in r['codes'] if replay.expected(code) == output]
        if len(matches) != 1:
            raise ValueError('Ambiguous correction')
        observed.append(matches[0])
    replay.execute(folder, path, rows, dict(confirmed=observed), True, source=fingerprint(rows))
    return observed


def fit(rows, observed, features, active):
    # Each request has separate outputs for the two possible preceding effects.
    if len(active) != len(set(active)) or any(type(i) is not int or not 0 <= i < len(rows) for i in active):
        raise ValueError('Unexpected confirmation')
    by_text = {}
    for i in sorted(active):
        row, code = rows[i], observed[i]
        key = inputs(row)
        if row['previous'] not in tuple(row['codes']) or code not in tuple(row['codes']):
            raise ValueError('Unbound transition')
        slot = row['codes'].index(row['previous'])
        pair = by_text.setdefault(key, [None, None])
        if pair[slot] is not None:
            raise ValueError('Duplicate source')
        pair[slot] = 1. if code == row['codes'][0] else -1.
    complete = sorted(text for text, values in by_text.items() if None not in values)
    if not complete:
        return {}
    x = torch.stack([features[k] for k in complete])
    y = torch.tensor([by_text[k] for k in complete])
    if not torch.isfinite(x).all():
        raise ValueError('Invalid training features')
    w, b = pooling.pilot.heads._linear(x, y)
    return dict(weight=w, bias=b)


def choose(row, vector, head, effect, *, blind=False):
    codes = row['codes']
    effects = [audit.ui.CATALOG[c][2] for c in codes]
    if effect not in effects:
        raise ValueError('Unexpected previous effect')
    scores = vector.double() @ head['weight'] + head['bias']
    if not torch.isfinite(scores).all():
        raise ValueError('Invalid decision')
    score = scores.mean() if blind else scores[effects.index(effect)]
    return codes[0] if score > 0 else codes[1] if score < 0 else None


def evaluate(folder, verify):
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha

    torch.set_num_threads(1)
    roots, _, _ = audit.load_roots(folder)
    parts = groups()
    rows = parts['practice']
    observed = labels(folder, rows)
    data = torch.load(folder / 'transitions.pt', weights_only=True, map_location='cpu')
    if (data['base'] != WEIGHT_SHA or sha(MODEL / 'model.safetensors') != WEIGHT_SHA
            or data['texts'] != sorted({inputs(r) for batch in parts.values() for r in batch})
            or data['features'].shape != (len(data['texts']), 1536)
            or not torch.isfinite(data['features']).all()):
        raise ValueError('Invalid capture')
    features = dict(zip(data['texts'], data['features'], strict=True))
    active = list(range(len(rows)))
    head = fit(rows, observed, features, active)
    out = folder / 'learning'
    if not verify:
        out.mkdir(exist_ok=False)
    path = out / 'head.pt'
    if not verify:
        torch.save(head, path)
    saved = torch.load(path, weights_only=True, map_location='cpu')
    if (saved.keys() != head.keys() or any(saved[k].dtype != v.dtype or not torch.equal(saved[k], v)
                                           for k, v in head.items())):
        raise ValueError('Different transition parameters')
    results = {}
    for split, batch in parts.items():
        results[split] = {}
        for name, blind in [('blind', True), ('history', False)]:
            predicted = [choose(r, features[inputs(r)], saved, roots[r['previous']].effect, blind=blind)
                         for r in batch]
            summary = audit.summarize(batch, predicted)
            results[split][name] = dict(choices=predicted, summary=summary)
            print(split, name, summary)
    files = [Path(p) for p in (__file__, audit.__file__, replay.__file__, pooling.__file__,
                               pooling.pilot.heads.__file__)]
    files.extend([folder / 'transitions.pt', folder / 'confirmed' / 'report.json', path])
    report = dict(format='spora-ui-transition-learning-v1', synthetic=True, cases=fingerprint(parts),
                  results=results, files={p.name: digest(p) for p in files})
    report_path = out / 'learning.json'
    if verify:
        if json.loads(report_path.read_bytes()) != report:
            raise ValueError('Transition replay mismatch')
    else:
        report_path.write_bytes(audit.demo.canonical_payload(report))
    held = parts['held']
    replay.execute(folder, out / 'held', held, dict(learned=results['held']['history']['choices']),
                   verify, source=digest(report_path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('phase', choices=('confirm', 'capture', 'train', 'verify'))
    args = parser.parse_args()
    if args.phase == 'confirm':
        confirm(args.folder)
    elif args.phase == 'capture':
        capture(args.folder)
    else:
        evaluate(args.folder, args.phase == 'verify')
