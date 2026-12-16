"""Seal label-free deletion forecasts before scoring against independent subset replays."""
import argparse
from pathlib import Path

import torch

from scripts import audit_spora_feedback_isolation as prior
from spora import research_role_withdrawal as risk

PIN = '9eabc9b6b860727219128f8366dcb7e9369f16da35ee3e928f845de072e872e2'
trial = prior.trial
sha = prior.topics.sha
FIELDS = ('current', 'winner', 'next', 'reachable', 'minimum', 'eligible', 'tied', 'near')


def observations():
    params, examples, old = prior.subsets.probe.inputs()
    tests = prior.load_cases(params, old)
    support, _ = prior.historical_units(params, examples, tests)
    model = prior.units.separate.IndependentRoles(*params)
    model.refresh(support)
    owners = {e[1]: i for i, e in enumerate(examples)}
    order = [owners[k] for k in model.units]
    inputs = []
    for _, x, _ in tests:
        parent, cut, candidates = risk.observe(model, x)
        if [owners[c.frame] for c in candidates] != order:
            raise ValueError('Unit order changed')
        inputs.append([parent, cut, [[c.similarity, c.prediction] for c in candidates]])
    return dict(synthetic=True, order=order, inputs=inputs)


def predict(data):
    order = data['order']
    if sorted(order) != list(range(12)) or len(data['inputs']) != sum(prior.GROUPS.values()):
        raise ValueError('Incomplete projection')
    # Ranks encode lexical tie order, not feedback arrival order. No text or targets.
    active = [[i for i, bit in enumerate(order) if mask & (1 << bit)] for mask in range(1 << len(order))]
    columns = []
    for parent, cut, projected in data['inputs']:
        pool = [risk.Candidate(f'{i:02}', sim, pred) for i, (sim, pred) in enumerate(projected)]
        if len(pool) != len(order):
            raise ValueError('Missing unit observation')
        column = []
        for indices in active:
            view = risk.forecast(parent, cut, (pool[i] for i in indices))
            winner = -1 if view.winner is None else order[int(view.winner)]
            column.append((view.current, winner, view.after_winner, sum(1 << y for y in view.reachable),
                           view.minimum or -1, view.eligible, int(view.tied), int(view.near)))
        columns.append(torch.tensor(column, dtype=torch.int8))
    return torch.stack(columns, dim=1)


def exhaustive(decisions, n):
    """Strict descendants only. Use actual child answers, never the predicted ranking."""
    if decisions.ndim != 2 or len(decisions) != 1 << n or not ((decisions >= 0) & (decisions <= 2)).all():
        raise ValueError('Invalid lattice')
    possible = torch.zeros_like(decisions)
    distance = torch.full_like(decisions, n+1)
    # Every path to a proper subset starts with exactly one active deletion.
    for k in range(1, n+1):
        masks = [i for i in range(len(decisions)) if i.bit_count() == k]
        for bit in range(n):
            src = torch.tensor([i for i in masks if i & (1 << bit)])
            dst = src ^ (1 << bit)
            possible[src] |= possible[dst] | (1 << decisions[dst])
            steps = torch.where(decisions[src] != decisions[dst], 1, distance[dst]+1)
            distance[src] = torch.minimum(distance[src], steps)
    distance[distance > n] = -1
    return possible, distance


def confusion(alarm, actual):
    return dict(tp=int((alarm & actual).sum()), fp=int((alarm & ~actual).sum()),
                fn=int((~alarm & actual).sum()), tn=int((~alarm & ~actual).sum()))


def evaluate(forecasts, decisions, winners, gold, n):
    if forecasts.shape != (1 << n, len(gold), len(FIELDS)) or decisions.shape != forecasts.shape[:2]:
        raise ValueError('Unmatched populations')
    current, key, following, possible, distance, count, tied, near = forecasts.unbind(2)
    if not torch.equal(current, decisions) or not torch.equal(key, winners):
        raise ValueError('Current selection differs from reference')
    reachable, minimum = exhaustive(decisions, n)
    if not torch.equal(possible, reachable) or not torch.equal(distance, minimum):
        raise ValueError('Incorrect reachable set or change distance')
    right = decisions == gold
    states = {}
    for name, select in [('none', count == 0), ('one', count == 1), ('multiple', count > 1),
                         ('tied', tied.bool()), ('near', near.bool())]:
        states[name] = dict(total=int(select.sum()), change=int((select & (distance > 0)).sum()),
                            wrong=int((select & ~right).sum()), stable_wrong=int((select & ~right & (distance < 0)).sum()))
    edges = []
    for bit in range(n):
        src = torch.arange(1 << n)
        src = src[(src & (1 << bit)) != 0]
        dst = src ^ (1 << bit)
        predicted = torch.where(key[src] == bit, following[src], current[src])
        if not torch.equal(predicted, decisions[dst]):
            raise ValueError('Incorrect single-step prediction')
        alarm = predicted != current[src]
        edges.append(dict(changes=confusion(alarm, decisions[src] != decisions[dst]),
                          regression=confusion(alarm, right[src] & ~right[dst]),
                          next_wrong=confusion(alarm, ~right[dst]),
                          repairs=int((~right[src] & right[dst]).sum())))
    totals = {name: {k: sum(e[name][k] for e in edges) for k in edges[0][name]}
              for name in ('changes', 'regression', 'next_wrong')}
    return dict(states=states, distance={str(i): int((distance == i).sum()) for i in distance.unique().tolist()},
                current_wrong=confusion(distance > 0, ~right), repairs=sum(e['repairs'] for e in edges), **totals)


def reference():
    previous = trial.pinned(trial.DATA/'spora-feedback-isolation-v2-20261216.json', PIN)
    params, examples, old = prior.subsets.probe.inputs()
    tests = prior.load_cases(params, old)
    support, checks = prior.historical_units(params, examples, tests)
    rows = prior.subsets.replay(params, examples, tests)
    joint = torch.tensor([r['local'] for r in rows])
    keys = torch.tensor([r['key'] for r in rows])
    keys, single = prior.isolated(params, examples, tests, support, keys, False)
    prior.check_history(checks, joint, keys, single)
    gold = torch.tensor([y for _, _, y in tests])
    for name, values in [('joint', joint), ('keys', keys), ('single', single), ('gold', gold)]:
        if trial.digest(values.to(torch.int8).numpy().tobytes()) != previous['decisions'][name]:
            raise ValueError('Reference changed: '+name)
    return single, keys, gold


def binding():
    return {Path(p).name: trial.digest(Path(p).read_bytes().replace(b'\r\n', b'\n'))
            for p in (__file__, risk.__file__, prior.__file__)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--predict', metavar='INPUT_SHA')
    action.add_argument('--score', metavar='PREDICTION_SHA')
    action.add_argument('--verify', metavar='RESULT_SHA')
    args = cli.parse_args()
    torch.set_num_threads(2)
    inputs, stream, manifest, result = [args.root/name for name in
                                       ('inputs.json', 'predictions.pt', 'manifest.json', 'result.json')]
    if args.prepare:
        data = observations()
        args.root.mkdir(parents=True, exist_ok=False)
        prior.topics.save(inputs, data)
        print('inputs', sha(inputs))
        return
    if args.predict:
        forecasts = predict(trial.pinned(inputs, args.predict))
        with stream.open('xb') as out:
            torch.save(forecasts, out)
        prior.topics.save(manifest, dict(inputs=args.predict, predictions=sha(stream), files=binding(), fields=list(FIELDS)))
        print('manifest', sha(manifest))
        return
    pin = args.score or trial.pinned(result, args.verify)['manifest']
    record = trial.pinned(manifest, pin)
    if (record['files'] != binding() or record['fields'] != list(FIELDS) or sha(stream) != record['predictions']):
        raise ValueError('Changed forecast')
    data = trial.pinned(inputs, record['inputs'])
    forecasts = torch.load(stream, map_location='cpu', weights_only=True)
    if args.verify and (data != observations() or not torch.equal(forecasts, predict(data))):
        raise ValueError('Non-reproducible projection or forecast')
    single, keys, gold = reference()
    summary = evaluate(forecasts, single, keys, gold, 12)
    report = dict(manifest=pin, parent=PIN, synthetic=True, publishable=False, summary=summary)
    if args.verify:
        if report != trial.pinned(result, args.verify):
            raise ValueError('Changed comparison')
    else:
        prior.topics.save(result, report)
    print(sha(result), summary)


if __name__ == '__main__':
    main()
