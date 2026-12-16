"""Prospective test of preserving actionable time queries across local edits."""
import argparse
from pathlib import Path

from scripts import audit_spora_date_edits as edits

study, trial, torch = edits.study, edits.trial, edits.torch
sha, read, save = edits.sha, edits.read, edits.save
SOURCE = study.ROOT/'runs/research/spora-date-edits-v1-20261216'
PIN = 'dcd03cdcd5383c266590e2b6bdb7acd1f0c04c934c238e6ce8894caf9db44e92'
DATA = study.ROOT/'data/spora-date-fallback-v1.json'


def plan():
    if (sha(SOURCE/'result.json') != PIN or read(SOURCE/'result.json')['plan'] != sha(SOURCE/'plan.json')
            or read(SOURCE/'plan.json') != edits.plan()):
        raise ValueError('Changed local edits')
    return dict(parent=PIN, script=sha(Path(__file__)), data=sha(DATA), synthetic=True,
                decision='One test only: use parent where only it agrees with fixed intent. Primary local. '
                'Compare raw local, exact, guarded nearest, guarded refit and intent-only dual override. '
                'Require more new pairs than simple controls, no losses, full added recall, no future '
                'sensitivity. Require all groups before generation. No tuning or release.')


def fresh():
    rows = []
    for group in study.FRESH:
        for patterns in read(DATA):
            if len(patterns) != 4:
                raise ValueError('Incomplete frame')
            for j, pattern in enumerate(patterns):
                if (pattern.count('{a}') != 1 or pattern.count('{b}') != 1 or pattern.count('，') != 1
                        or pattern.index('{a}') > pattern.index('{b}')):
                    raise ValueError('Invalid markers')
                if group == study.FRESH[0]:
                    pattern = pattern.replace('，', '')
                rows.append((group, pattern.format(a='甲日', b='乙日'), trial.ROLES[j], trial.INTENTS[j], pattern, j))
    if len(rows) != 64 or len({r[1] for r in rows}) != 64:
        raise ValueError('Repeated or missing new questions')
    return rows


def inputs():
    prior, bank, expected = study.prepare_inputs()
    extra = torch.load(edits.drift.SOURCE/'features.pt', map_location='cpu', weights_only=True)
    if list(extra) != expected:
        raise ValueError('Changed parent features')
    bank.update(extra)
    rows = fresh()
    windows = [s for r in rows for s in study.views.windows(r[1])]
    trained = {s for r in prior if r[0] in ('seed', 'added') for s in study.views.windows(r[1])}
    if any(r[1] in bank for r in rows) or trained.intersection(windows):
        raise ValueError('Question or training window reused')
    needed = dict.fromkeys([r[1] for r in rows] + windows)
    return prior, rows, bank, [s for s in needed if s not in bank]


def compatible(pair, intent):
    return trial.INTENTS[trial.ROLES.index(tuple(pair))] == intent


def fallback(parent, proposed, intents):
    return [a if compatible(a, i) and not compatible(b, i) else b
            for a, b, i in zip(parent, proposed, intents, strict=True)]


def controls(predictions, intents):
    parent = predictions['parent']
    result = dict(predictions)
    for name in ('local', 'nearest', 'refit'):
        result['guard_'+name] = fallback(parent, predictions[name], intents)
    # Only dual intents imply a unique pair. Leave both single-date orders untouched.
    result['dual'] = [p if i == 0 else list(trial.ROLES[i+1]) for p, i in zip(parent, intents, strict=True)]
    return result


def measure(rows, predictions, intents):
    scores = {}
    arms = controls(predictions, intents)
    for name in dict.fromkeys(['parent', *arms]):
        pred = arms[name]
        metrics = trial.metric(rows, pred, intents)
        old, pairs, calendar = edits.outcomes(metrics)
        if name == 'parent':
            baseline, reference = old, pairs
        scores[name] = dict(metrics=metrics, calendar=calendar, old=edits.compare(baseline, old),
                            pairs=edits.compare(reference, pairs))
    return scores


def evaluate(prior, rows, bank):
    result = read(SOURCE/'result.json')
    full = result['states'][result['trajectory'][12]['state']]
    groups = list(dict.fromkeys(r[0] for r in prior))
    arms = dict(**full['arms'], refit=result['refit'])
    old = {k: [p for g in groups for p in a['metrics'][g]['roles']] for k, a in arms.items()}
    ip = [i for g in groups for i in arms['parent']['metrics'][g]['intent']]
    regression = measure(prior, old, ip)
    if any(regression[k] != a for k, a in arms.items()):
        raise ValueError('Regression scores changed')

    train = [r for r in prior if r[0] in ('seed', 'added')]
    if [r[0] for r in train] != ['seed']*12 + ['added']*12:
        raise ValueError('Unexpected training order')
    all_rows = train + rows
    names = [s for row in all_rows for s in study.views.windows(row[1])]
    x = torch.stack([bank[s] for s in names])
    center, anchors, head = edits.seed_head(x[:24], [y for r in train[:12] for y in r[2]])
    q = edits.F.normalize(x-center, dim=1)
    model = edits.research_independent_roles.IndependentRoles(
        edits.F.pad(head, (0, 1)), anchors, {names[i]: q[i] for i in range(24, 48)})
    model.refresh({k: (v['label'], v['rows']) for k, v in full['state']['units'].items()})
    state = edits.snapshot(model, q[48:], names[48:])
    if state['units'] != full['state']['units']:
        raise ValueError('Changed corrections')
    keep = list(range(len(train)))
    whole = torch.stack([bank[r[1]] for r in all_rows])
    intent, ih = trial.classify(whole, [r[3] for r in all_rows], keep, 3, True)
    refit, rh = trial.classify(x.reshape(len(all_rows), 2, -1), [r[2] for r in all_rows], keep, 2, True)
    saved = read(edits.drift.SOURCE/'result.json')['results']['window']['updated']
    if ih != saved['intent'] or rh != saved['role']:
        raise ValueError('Changed classifiers')
    pred = dict(**state['predictions'], refit=refit[len(train):])
    return dict(regression=regression, fresh=measure(rows, pred, intent[len(train):]), chosen=state['chosen'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--encode')
    mode.add_argument('--evaluate')
    mode.add_argument('--verify')
    args = parser.parse_args()
    torch.set_num_threads(6)
    binding = plan()
    prior, rows, bank, texts = inputs()
    spec, path, manifest, output = (args.root/p for p in ('plan.json', 'features.pt', 'manifest.json', 'result.json'))
    if args.prepare:
        args.root.mkdir(exist_ok=False)
        save(spec, binding)
        print('Plan', sha(spec), 'new', len(texts))
        return
    if read(spec) != binding:
        raise ValueError('Plan drift')
    if args.encode is not None:
        if sha(spec) != args.encode or any(p.exists() for p in (path, manifest, output)):
            raise ValueError('Fresh plan required')
        info = study.parent.extract(texts, bank, path, study.parent.plan())
        if plan() != binding:
            raise ValueError('Changed extraction inputs')
        save(manifest, dict(plan=sha(spec), **info))
        print('Manifest', sha(manifest), info)
        return
    if args.verify is not None and sha(output) != args.verify:
        raise ValueError('Changed results')
    expected = args.evaluate if args.evaluate is not None else read(output)['manifest']
    if (sha(manifest) != expected or read(manifest)['plan'] != sha(spec)
            or read(manifest)['features'] != sha(path)):
        raise ValueError('Changed feature bank')
    extra = torch.load(path, map_location='cpu', weights_only=True)
    if list(extra) != texts:
        raise ValueError('Feature order changed')
    result = dict(manifest=expected, **evaluate(prior, rows, bank | extra))
    if args.verify is not None:
        if read(output) != result:
            raise ValueError('Replay drift')
        print('Verified')
    else:
        save(output, result)
    print('Result', sha(output))
    for name, arm in result['fresh'].items():
        old = result['regression'][name]
        print(name, old['metrics']['added']['final_correct'], old['old'], old['pairs'], arm['pairs'],
              arm['calendar']['paired']['groups'], {k: sum(arm['calendar'][g][k] for g in study.FRESH)
              for k in ('correct', 'gaps_correct', 'unresolved', 'wrong_empty', 'future_sensitive')})


if __name__ == '__main__':
    main()
