"""Replay reversible error-only date-role edits on sealed synthetic features."""
import argparse
from pathlib import Path

from scripts import audit_spora_date_interference as drift
from spora import research_independent_roles, research_owner_learning, research_relation_chain, research_ttt_ntp

study, trial, torch = drift.study, drift.trial, drift.torch
sha, read, save = drift.sha, drift.read, drift.save
F = torch.nn.functional
SOURCE = study.ROOT/'runs/research/spora-date-interference-v1-20261216'
PIN = '9988a02ebc694b73f02771f8ee5f71fb352592ddd080bff4ed8568c05d9f6149'


def plan():
    if (sha(SOURCE/'result.json') != PIN or read(SOURCE/'result.json')['plan'] != sha(SOURCE/'plan.json')
            or read(SOURCE/'plan.json') != drift.plan()):
        raise ValueError('Changed interference study')
    modules = (research_independent_roles, research_owner_learning, research_relation_chain, research_ttt_ntp)
    return dict(parent=PIN, script=sha(Path(__file__)), modules={m.__name__: sha(Path(m.__file__)) for m in modules},
                synthetic=True, threads=torch.get_num_threads(), decision=(
                    'Freeze updated intent and seed role head. Edit only seed errors on added windows. '
                    'Primary: closest eligible independent residual. Controls: exact window, nearest vote, '
                    'full refit, no date edits. Require full added recall, no regression losses, no future '
                    'sensitivity, exact rebuild and gains beyond exact lookup before fresh validation. No release.'))


def digest(x):
    return trial.spans.base.digest(x.numpy().tobytes())


def seed_head(x, labels):
    center = x.mean(0)
    anchors = F.normalize((x-center).float(), dim=1)
    targets = F.one_hot(torch.tensor(labels), 2).float()
    head = anchors.T @ torch.linalg.solve(anchors @ anchors.T + .1*torch.eye(len(x)), targets)
    return center, anchors, head


def corrections(entries, active):
    # Equal windows share a unit, but withdrawing one receipt must not drop the other.
    support = {}
    seen = {}
    for i in sorted(active):
        for key, label, prior in entries[i]:
            if label not in (0, 1) or seen.setdefault(key, label) != label:
                raise ValueError('Conflicting date feedback')
            if label != prior:
                support.setdefault(key, (label, []))[1].append(i)
    return support


def snapshot(model, queries, windows):
    # The legacy three-way fitter has an unused zero column. Never let it vote.
    scores = queries @ model.base[:, :2]
    prior = scores.argmax(1)
    exact, nearest, local = prior.clone(), prior.clone(), prior.clone()
    units, chosen = {}, [-1]*len(queries)
    drift_max = 0.
    if model.units:
        similarity, index = (queries @ model.keys.T).max(1)
        eligible = similarity > (queries @ model.anchors.T).amax(1) + 1e-6
        chosen = torch.where(eligible, index, -1).tolist()
        for j, (key, ((label, receipts), bank)) in enumerate(model.units.items()):
            units[key] = dict(label=label, rows=list(receipts), feature=digest(model.keys[j]),
                              direction=digest(bank.keys), coefficients=digest(bank.values))
            drift_max = max(drift_max, float(bank.read(model.anchors).abs().max()))
            mask = eligible & (index == j)
            nearest[mask] = label
            local[mask] = (scores[mask] + bank.read(queries[mask])[:, :2]).argmax(1)
        for k, window in enumerate(windows):
            if window in model.units:
                exact[k] = model.units[window][0][0]
    if drift_max > 1e-5:
        raise ValueError('Protected scores moved')
    predictions = {name: pred.reshape(-1, 2).tolist() for name, pred in
                   [('parent', prior), ('exact', exact), ('nearest', nearest), ('local', local)]}
    return dict(units=units, chosen=chosen, anchor_drift=drift_max, predictions=predictions)


def compare(before, after):
    pairs = list(zip(before, after, strict=True))
    return dict(total=len(pairs), correct=sum(after), gained=pairs.count((False, True)),
                lost=pairs.count((True, False)))


def outcomes(metrics):
    old = [v for g, m in metrics.items() if g not in ('seed', 'added', *study.FRESH) for v in m['final']]
    audit = study.audit(metrics)
    both = [a and b for a, b in zip(*(audit[g]['complete'] for g in study.FRESH), strict=True)]
    return old, both, audit


def evaluate():
    rows, bank, texts = study.prepare_inputs()
    extra = torch.load(drift.SOURCE/'features.pt', map_location='cpu', weights_only=True)
    if list(extra) != texts:
        raise ValueError('Feature order changed')
    bank.update(extra)
    windows = [s for row in rows for s in study.views.windows(row[1])]
    x = torch.stack([bank[s] for s in windows])
    groups = list(dict.fromkeys(r[0] for r in rows))
    if [r[0] for r in rows] != [g for g in groups for r in rows if r[0] == g]:
        raise ValueError('Unexpected split order')
    seed, added = ([i for i, r in enumerate(rows) if r[0] == name] for name in ('seed', 'added'))
    refs = read(SOURCE/'result.json')['results']
    base, refit = refs['seed_seed'], refs['updated_updated']
    intent = [p for g in groups for p in base['metrics'][g]['intent']]
    center, anchors, head = seed_head(x.reshape(len(rows), 2, -1)[seed].flatten(0, 1),
                                      [y for i in seed for y in rows[i][2]])
    if dict(center=digest(center), weights=digest(head)) != base['role']:
        raise ValueError('Seed weights changed')
    q = F.normalize(x-center, dim=1)
    prior = (q @ head).argmax(1).tolist()
    entries = {i: [(windows[2*i+j], label, prior[2*i+j]) for j, label in enumerate(rows[i][2])] for i in added}
    features = {windows[2*i+j]: q[2*i+j] for i in added for j in (0, 1)}

    def new_model():
        return research_independent_roles.IndependentRoles(F.pad(head, (0, 1)), anchors, features)

    old, both, _ = outcomes(base['metrics'])

    def score(pred):
        metrics = trial.metric(rows, pred, intent)
        history, paired, audit = outcomes(metrics)
        return dict(metrics=metrics, calendar=audit, old=compare(old, history), pairs=compare(both, paired))

    full = score([p for g in groups for p in refit['metrics'][g]['roles']])
    if full['metrics'] != refit['metrics']:
        raise ValueError('Refit endpoint changed')
    live, states, trajectory = new_model(), [], []
    path = [added[:i] for i in range(len(added)+1)] + [added[i:] for i in range(1, len(added)+1)]
    for active in path:
        support = corrections(entries, active)
        previous = live.units
        live.refresh(support)
        fresh = new_model()
        fresh.refresh(dict(reversed(list(support.items()))))
        state = snapshot(live, q, windows)
        if state != snapshot(fresh, q, windows):
            raise ValueError('Rebuild mismatch')
        for key in previous.keys() & live.units.keys():
            if previous[key][0] == live.units[key][0] and previous[key] is not live.units[key]:
                raise ValueError('Retained unit replaced')
        if not states or state != states[-1]['state']:
            arms = {name: score(pred) for name, pred in state['predictions'].items()}
            if arms['parent']['metrics'] != base['metrics']:
                raise ValueError('Parent prediction drift')
            states.append(dict(state=state, arms=arms))
        trajectory.append(dict(active=active, state=len(states)-1))
    if states[0] != states[-1] or live.units:
        raise ValueError('Date rollback failed')
    return dict(refit=full, trajectory=trajectory, states=states)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--run')
    mode.add_argument('--verify')
    args = cli.parse_args()
    torch.set_num_threads(6)
    binding = plan()
    spec, output = args.root/'plan.json', args.root/'result.json'
    if args.prepare:
        args.root.mkdir(exist_ok=False)
        save(spec, binding)
        print('Plan', sha(spec))
        return
    if read(spec) != binding or (args.run is not None and (sha(spec) != args.run or output.exists())):
        raise ValueError('Expected matching plan and fresh output')
    if args.verify is not None and sha(output) != args.verify:
        raise ValueError('Result changed')
    result = dict(plan=sha(spec), **evaluate())
    if plan() != binding:
        raise ValueError('Inputs changed during replay')
    if args.verify is not None:
        if result != read(output):
            raise ValueError('Replay drift')
        print('Verified')
    else:
        save(output, result)
    print('Result', sha(output))
    full = result['states'][result['trajectory'][len(result['trajectory'])//2]['state']]
    print('Units', len(full['state']['units']), 'anchor drift', full['state']['anchor_drift'])
    for name, arm in dict(**full['arms'], refit=result['refit']).items():
        print(name, arm['metrics']['added']['final_correct'], arm['old'], arm['pairs'],
              {k: sum(arm['calendar'][g][k] for g in study.FRESH) for k in
               ('correct', 'gaps_correct', 'unresolved', 'future_sensitive')})


if __name__ == '__main__':
    main()
