"""Compare joint and isolated edits on the same synthetic support lattice and frozen queries."""
import argparse
from pathlib import Path

import torch

from scripts import audit_spora_feedback_subsets as subsets
from scripts import probe_spora_role_subspace as topics
from scripts.check_spora_feedback_subsets import first_failures

trial, units = subsets.prior, topics.prior
ROOT = trial.DATA/'spora-role-subspace-v1-20261215'
PIN = '95c2783c8607b71a5006ea522e99b4be11c11eddd1ba80d4eeb1e3e8b2f66b3d'
PREVIOUS = '69425c51e193eaa2da173975a774938f9db9bf218d36bdad10a54de1099a2ac4'
GROUPS = {'topics': 96, 'routing': 96, 'independent': 48, 'old': 56}


def load_cases(params, old):
    tests = []
    expected = None
    for root, module, pin in ((ROOT, topics, PIN), (topics.source.SOURCE, topics.run, topics.source.PIN),
                              (topics.run.SOURCE, units, topics.run.PIN)):
        saved = trial.pinned(root/'result.json', pin)
        if 'extraction' in saved:
            record = trial.pinned(root/'extraction.json', saved['extraction'])
            plan, manifest = record['plan'], record['features']
        else:
            manifest = saved['manifest']
            plan = trial.pinned(root/'features.json', manifest)['plan']
        meta = trial.pinned(root/'features.json', manifest)
        if expected is not None and expected != plan:
            raise ValueError('Different frozen feature lineage')
        expected = plan.get('protocol', plan.get('encoder', plan))
        for path in (module.DATA, Path(module.__file__)):
            if trial.digest(path.read_bytes().replace(b'\r\n', b'\n')) != plan['files'][path.name]:
                raise ValueError('Changed evaluation protocol')
        if topics.sha(root/'features.pt') != meta['features'] or meta['checked'] != 12:
            raise ValueError('Unverified features')
        features = torch.load(root/'features.pt', map_location='cpu', weights_only=True)
        cases = list(module.cases(params))
        if list(features) != [s for _, s, _ in cases]:
            raise ValueError('Changed feature order')
        tests.extend((g, features[s], y) for g, s, y in cases if g != 'cal')
    if expected['source'] != trial.ROLE or expected['layer'] != 14 or expected['model'] != units.loader.WEIGHT_SHA:
        raise ValueError('Unexpected encoder')
    tests.extend(('old', x, y) for _, x, y in old)
    if len(tests) != sum(GROUPS.values()):
        raise ValueError('Unexpected query count')
    return tests


def historical_units(params, examples, tests):
    reference = trial.pinned(topics.run.SOURCE/'result.json', topics.run.PIN)['steps']
    history = trial.pinned(ROOT/'result.json', PIN)['steps']
    routes = trial.pinned(topics.source.SOURCE/'result.json', topics.source.PIN)['steps']
    index = {e[1]: i for i, e in enumerate(examples)}
    model = units.separate.IndependentRoles(*params)
    checkpoints = []
    full = {}
    for (name, support), sealed, record, routed in zip(units.history(units.review.audit.tokenizer()),
                                                      reference, history, routes, strict=True):
        model.refresh(support)
        if not name == sealed['name'] == record['name'] == routed['name'] or units.signature(model) != sealed['units']:
            raise ValueError('Different historical unit or support')
        if any(y != examples[index[k]][3] for k, (y, _) in support.items()):
            raise ValueError('Unexpected label')
        # The subspace experiment's 'local' is density-corrected, not raw cosine.
        router = topics.run.routing.RoleRouting(model)
        joint = units.roles.LocalRoles(*params, support)
        offsets, predictions = {}, []
        for group, x, y in tests:
            i = offsets.get(group, 0)
            offsets[group] = i+1
            r = record['results'][group]
            parent, decisions = router.read(x)
            for method, saved in [('local', r), ('raw', routed['results'].get(group))]:
                if saved is None:
                    if group not in topics.TEST:
                        raise ValueError('Missing routing reference')
                    continue
                pred, _, frame = decisions[method]
                if (saved['labels'][i] != y or saved['parent'][i] != parent or saved[method]['pred'][i] != pred
                        or saved[method]['selected'][i] != index.get(frame)):
                    raise ValueError(f'Historical {method} mismatch at {name}, {group}, {i}')
            pred, _, frame = decisions['raw']
            direct = joint.read(x)
            if direct['nearest_key'] != frame:
                raise ValueError('Scalar routing mismatch')
            predictions.append((direct['local'], index.get(frame, -1), pred))
        if offsets != {g: len(r['labels']) for g, r in record['results'].items() if g not in ('anchors', 'seen')}:
            raise ValueError('Different historical groups')
        checkpoints.append((sum(1 << index[k] for k in support), torch.tensor(predictions)))
        if name == 'add12':
            full = support
    if len(checkpoints) != 28 or len(full) != 12:
        raise ValueError('Incomplete history')
    return full, checkpoints


def isolated(params, examples, tests, support, keys, verify):
    # One fixed residual per winner. At verification use actual single-support readers
    # to check eligibility, winner order, and predictions independently of joint scores.
    model = units.separate.IndependentRoles(*params)
    model.refresh(support)
    q = torch.stack([x for _, x, _ in tests])
    base = q @ params[0]
    table = [base.argmax(1)]
    eligible = []
    for _, frame, _, y in examples:
        if verify:
            model.refresh({frame: support[frame]})
            decisions = [model.read(x) for x in q]
            table.append(torch.tensor([d['single'] for d in decisions]))
            eligible.append([d['selected'] is not None for d in decisions])
            if model.read(params[2][frame])['single'] != y or any(
                    model.read(x)['single'] != int((x @ params[0]).argmax()) for x in params[1]):
                raise ValueError('Failed single-unit control')
        else:
            bank = model.units[frame][1]
            table.append((base + bank.read(q)).argmax(1))
    if verify:
        masks = torch.arange(len(keys))
        selected = torch.full_like(keys, -1)
        for j, x in enumerate(q):
            ranked = sorted((i for i in range(len(examples)) if eligible[i][j]),
                            key=lambda i: (-float(x @ params[2][examples[i][1]]), examples[i][1]))
            for i in reversed(ranked):
                selected[(masks & (1 << i)) != 0, j] = i
        # Check all FP32 matrix-vector selections close to the threshold, including
        # possible reduction changes with different numbers of rows in the matrix.
        x = torch.stack([params[2][e[1]] for e in examples])
        margin = q.double() @ x.double().T - (q.double() @ params[1].double().T).amax(1, keepdim=True)
        near = ((margin - 1e-6).abs() < 2e-6).any(1).nonzero().flatten().tolist()
        order = sorted(range(len(examples)), key=lambda i: examples[i][1])
        thresholds = [(params[1] @ q[j]).max() for j in near]
        cut = torch.stack(thresholds) + 1e-6 if near else None
        for mask in range(1, len(keys)) if near else ():
            idx = torch.tensor([i for i in order if mask & (1 << i)])
            active = x[idx]
            best, pos = torch.stack([active @ q[j] for j in near]).max(1)
            if not torch.equal(torch.where(best > cut, idx[pos], -1), selected[mask, near]):
                raise ValueError('Scalar FP32 selection depends on support shape')
        if (keys != selected).any():
            print('FP64 retrieval differences by question:',
                  {j: int((keys[:, j] != selected[:, j]).sum()) for j in range(len(q))
                   if not torch.equal(keys[:, j], selected[:, j])})
        keys = selected
    return keys, torch.stack(table).gather(0, keys + 1)


def patterns(failures, n):
    # Identify which membership bits can change the failure indicator. Require
    # the compressed truth table to reproduce every observed mask exactly.
    masks = torch.arange(1 << n)
    output = {}
    for j in failures.any(0).nonzero().flatten().tolist():
        bad = failures[:, j]
        bits = [i for i in range(n) if not torch.equal(bad, bad[masks ^ (1 << i)])]
        restricted = masks & sum(1 << i for i in bits)
        if not torch.equal(bad, bad[restricted]):
            raise ValueError('Incomplete failure pattern')
        output[str(j)] = dict(bits=bits, failed_masks=restricted[bad].unique().tolist(), count=int(bad.sum()))
    return output


def compare(keys, joint, single, gold, n):
    shape = (1 << n, len(gold))
    if any(t.shape != shape for t in (keys, joint, single)) or not torch.equal(joint[0], single[0]):
        raise ValueError('Unmatched populations or parents')
    src, dst = torch.tensor([(i, j) for i in range(1 << n) for j in subsets.children(i)]).T
    common = (joint[0] == gold) & (joint[-1] == gold) & (single[-1] == gold)
    result = dict(questions=len(gold), parent=int((joint[0] == gold).sum()), common=int(common.sum()))
    result['patterns'] = patterns((single != gold) & common, n)
    same = keys[src] == keys[dst]
    off = (keys[dst] == -1) & ~same
    for arm, pred in [('joint', joint), ('single', single)]:
        right = pred == gold
        lost = right[0] & ~right
        wrong = ~right & (pred != 2)
        transient = ~right & common
        flags = transient.any(1).tolist()
        flips = pred[src] != pred[dst]
        regressions = right[src] & ~right[dst]
        edges = {}
        for name, route in [('same', same), ('switch', ~same & ~off), ('off', off)]:
            edges[name] = dict(total=int(route.sum()), flips=int((flips & route).sum()),
                               regressions=int((regressions & route).sum()),
                               common_losses=int((regressions & route & common).sum()))
        if arm == 'single' and edges['same']['flips']:
            raise ValueError('Isolated update changed an unrelated prediction')
        result[arm] = dict(full=int(right[-1].sum()), full_lost=int(lost[-1].sum()),
                           full_wrong=int(wrong[-1].sum()), full_invented=int((wrong[-1] & (gold == 2)).sum()),
                           correct=int(right.sum()), wrong=int(wrong.sum()), lost=int(lost.sum()),
                           ever_lost=int(lost.any(0).sum()), worst=int(right.sum(1).min()),
                           own_transient=int((lost & right[-1]).sum()), common_losses=int(transient.sum()),
                           affected=sum(flags), orders=first_failures(flags, n), edges=edges)
    return result


def check_history(checkpoints, joint, keys, single):
    for mask, sealed in checkpoints:
        observed = torch.stack([joint[mask], keys[mask], single[mask]], dim=1)
        if not torch.equal(observed, sealed):
            raise ValueError(f'Scalar mismatch at {mask}: {(observed != sealed).nonzero().tolist()[:5]}')
    previous = trial.pinned(trial.DATA/'spora-feedback-subsets-v1-20261216.json', PREVIOUS)
    for i, row in enumerate(previous['rows']):
        if row['mask'] != i or row['local'] != joint[i, -56:].tolist() or row['key'] != keys[i, -56:].tolist():
            raise ValueError('Previous subset decisions drifted')


def run(verify):
    params, examples, old = subsets.probe.inputs()
    tests = load_cases(params, old)
    support, checkpoints = historical_units(params, examples, tests)
    rows = subsets.replay(params, examples, tests, independent=verify)
    joint = torch.tensor([r['local'] for r in rows])
    keys = torch.tensor([r['key'] for r in rows])
    gold = torch.tensor([y for _, _, y in tests])
    original = keys
    keys, single = isolated(params, examples, tests, support, keys, verify)
    if verify:
        # Reuse only the independently solved ungated FP64 scores, not its FP64
        # threshold decision. The specification is the historical FP32 reader.
        raw = torch.tensor([r['raw'] for r in rows])
        projected = torch.where(keys >= 0, raw, joint[0])
        if ((keys != original) & (keys >= 0) & (original >= 0)).any():
            raise ValueError('Unexpected alternate winner, need explicit score comparison')
        alternate = torch.where(original >= 0, raw, joint[0])
        if not torch.equal(joint, alternate):
            raise ValueError('Inconsistent FP64 local readout')
        single64 = torch.stack([raw[0]] + [raw[1 << i] for i in range(len(examples))]).gather(0, original+1)
        print('FP64 vs historical decision differences: joint', int((joint != projected).sum()),
              'single', int((single64 != single).sum()))
        joint = projected
    check_history(checkpoints, joint, keys, single)
    summary = {}
    offset = 0
    for name, count in GROUPS.items():
        sl = slice(offset, offset+count)
        summary[name] = compare(keys[:, sl], joint[:, sl], single[:, sl], gold[sl], len(examples))
        offset += count
    # One byte per decision, in increasing mask and then frozen query order.
    hashes = {k: trial.digest(v.to(torch.int8).contiguous().numpy().tobytes()) for k, v in
              [('joint', joint), ('single', single), ('keys', keys), ('gold', gold)]}
    return dict(synthetic=True, publishable=False, parents=[PIN, PREVIOUS], decisions=hashes,
                files={Path(p).name: trial.digest(Path(p).read_bytes().replace(b'\r\n', b'\n'))
                       for p in (__file__, subsets.__file__, units.separate.__file__)}, summary=summary)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('result', type=Path)
    cli.add_argument('--verify')
    args = cli.parse_args()
    torch.set_num_threads(2)
    result = run(bool(args.verify))
    if args.verify:
        if trial.pinned(args.result, args.verify) != result:
            raise ValueError('Independent comparison mismatch')
    else:
        topics.save(args.result, result)
    print(topics.sha(args.result))
    for group, report in result['summary'].items():
        print(group, report)
