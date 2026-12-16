"""Retrospective coverage of frozen single-unit decisions at synthetic add12."""
import argparse
from pathlib import Path

import torch

from scripts import audit_spora_withdrawal_forecast as history

prior, trial = history.prior, history.trial
ROOT = trial.DATA/'spora-withdrawal-forecast-v1-20261216'
PIN = '63816b3657c3c08337ce21d8347f2c2da8061aa84b50eb71641ce38aa2a150df'


def project(model, x, saved):
    parent, cut, previous = saved
    scores = x @ model.base
    if int(scores.argmax()) != parent or float((model.anchors @ x).max() + 1e-6) != cut:
        raise ValueError('Changed parent or gate')
    outputs, eligible = [parent], [True]
    # The old projection substitutes the parent outside the gate. Recover every raw output.
    for (_, bank), sim, (old_sim, old_pred) in zip(model.units.values(), (model.keys @ x).tolist(),
                                                  previous, strict=True):
        logits = scores + bank.read(x)
        pred = int(logits.argmax())
        if not torch.isfinite(logits).all() or sim != old_sim or (pred if sim > cut else parent) != old_pred:
            raise ValueError('Changed historical projection')
        outputs.append(pred)
        eligible.append(sim > cut)
    return outputs, eligible


def snapshot():
    record = trial.pinned(ROOT/'result.json', PIN)
    meta = trial.pinned(ROOT/'manifest.json', record['manifest'])
    data = trial.pinned(ROOT/'inputs.json', meta['inputs'])
    stream = ROOT/'predictions.pt'
    if (record['parent'] != history.PIN or history.sha(stream) != meta['predictions']
            or meta['files'] != history.binding() or meta['fields'] != list(history.FIELDS)):
        raise ValueError('Changed forecast lineage')
    forecast = torch.load(stream, map_location='cpu', weights_only=True)[-1].long()
    params, examples, old = prior.subsets.probe.inputs()
    tests = prior.load_cases(params, old)
    support, checks = prior.historical_units(params, examples, tests)
    model = prior.units.separate.IndependentRoles(*params)
    model.refresh(support)
    order = [e[1] for e in examples]
    if [order.index(k) for k in model.units] != data['order'] or len(model.units) != 12:
        raise ValueError('Changed unit order')
    rows = [project(model, x, saved) for (_, x, _), saved in zip(tests, data['inputs'], strict=True)]
    outputs, eligible = map(torch.tensor, zip(*rows, strict=True))
    current, winners, _, reachable, _, counts, _, _ = forecast.T
    selected = [model.read(x) for _, x, _ in tests]
    actual = torch.tensor([order.index(d['selected']) if d['selected'] else -1 for d in selected])
    possible = sum(2**y * ((outputs == y) & eligible).any(1).long() for y in range(3))
    if (not torch.equal(current, torch.tensor([d['single'] for d in selected])) or not torch.equal(actual, winners)
            or not torch.equal(counts, eligible[:, 1:].sum(1)) or not torch.equal(possible, reachable)
            or not any(mask == 4095 and torch.equal(values[:, 1:], forecast[:, [1, 0]]) for mask, values in checks)):
        raise ValueError('Changed full-support decisions')
    gold = torch.tensor([y for _, _, y in tests])
    isolation = trial.pinned(trial.DATA/'spora-feedback-isolation-v2-20261216.json', history.PIN)
    if trial.digest(gold.to(torch.int8).numpy().tobytes()) != isolation['decisions']['gold']:
        raise ValueError('Changed scoring labels')
    groups = [g for g, _, _ in tests]
    return groups, outputs, eligible, current, gold


def summarize(outputs, eligible, current, gold):
    right = outputs == gold[:, None]
    parent, chosen = right[:, 0], current == gold
    valid = (right & eligible).any(1)
    alternate = (right[:, 1:] & eligible[:, 1:]).any(1)
    any_right = right.any(1)
    if not eligible[:, 0].all() or not (((outputs == current[:, None]) & eligible).any(1)).all():
        raise ValueError('Inconsistent candidate set')
    return dict(total=len(gold), parent=int(parent.sum()), current=int(chosen.sum()),
                eligible=int(valid.sum()), all=int(any_right.sum()),
                lost_parent=int((~chosen & parent).sum()), gained=int((chosen & ~parent).sum()),
                rerank_only=int((~chosen & alternate).sum()), parent_only=int((~chosen & parent & ~alternate).sum()),
                either=int((~chosen & parent & alternate).sum()), unit_only=int((~chosen & ~parent & alternate).sum()),
                outside_only=int((~valid & any_right).sum()),
                uncovered=int((~any_right).sum()), unanimous_wrong=int((~any_right & (outputs == outputs[:, :1]).all(1)).sum()),
                all_classes=int(sum((outputs == y).any(1).long() for y in range(3)).eq(3).sum()))


def matched(outputs, eligible, current, gold):
    """Rows are contrasts, columns are related questions, last axis indexes the same reader."""
    right = outputs == gold[:, :, None]
    valid = right & eligible
    return dict(total=len(gold), parent=int(right[:, :, 0].all(1).sum()),
                current=int((current == gold).all(1).sum()),
                eligible=int(valid.any(2).all(1).sum()), all=int(right.any(2).all(1).sum()),
                shared_eligible=int(valid.all(1).any(1).sum()), shared_all=int(right.all(1).any(1).sum()),
                parent_changes=int((outputs[:, :, 0] != outputs[:, :1, 0]).any(1).sum()),
                current_changes=int((current != current[:, :1]).any(1).sum()))


def evaluate(groups, outputs, eligible, current, gold):
    data = outputs, eligible, current, gold
    ranges, start = {}, 0
    for name, size in prior.GROUPS.items():
        ranges[name] = torch.arange(start, start + size)
        start += size
    expected = [*prior.topics.TEST, *(g+t for g in prior.topics.run.GROUPS for t in prior.topics.run.TOPICS),
                'first', 'second']
    if groups != [g for g in expected for _ in range(24)] + ['old']*56 or gold[:240].tolist() != [0, 1, 2]*80:
        raise ValueError('Unexpected topic or role alignment')
    slices = dict(total=torch.arange(start), **ranges, explicit=gold != 2, unresolved=gold == 2,
                  first_role=gold == 0, second_role=gold == 1)
    scores = {name: summarize(*(v[idx] for v in data)) for name, idx in slices.items()}
    # Old stories contain two distinct clauses repeated under swapped names, not minimal role triples.
    pairs = {name: idx.reshape(-1, 3)[:, :2] for name, idx in ranges.items() if name != 'old'}
    pairs['combined'] = torch.cat(list(pairs.values()))
    crosses = {'topics': ranges['topics'].reshape(4, 24).T,
               'routing': ranges['routing'].reshape(2, 2, 24).transpose(1, 2).reshape(-1, 2)}
    for idx in crosses.values():
        if not (gold[idx] == gold[idx[:, :1]]).all():
            raise ValueError('Mismatched topic contrast')
    def compare(index):
        return {name: matched(*(v[idx] for v in data)) for name, idx in index.items()}
    return dict(scores=scores, pairs=compare(pairs), across_topics=compare(crosses),
                outside_different=int(((outputs != outputs[:, :1]) & ~eligible).sum()),
                eligible_cells=int(eligible[:, 1:].sum()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('result', type=Path)
    cli.add_argument('--verify', metavar='RESULT_SHA')
    args = cli.parse_args()
    torch.set_num_threads(2)
    saved = trial.pinned(args.result, args.verify) if args.verify else None
    groups, *data = snapshot()
    result = dict(synthetic=True, publishable=False, parent=PIN, snapshot='add12',
                  script=trial.digest(Path(__file__).read_bytes().replace(b'\r\n', b'\n')),
                  matrices=[trial.digest(x.numpy().tobytes()) for x in data], summary=evaluate(groups, *data))
    if args.verify:
        if saved != result:
            raise ValueError('Coverage replay changed')
    else:
        prior.topics.save(args.result, result)
    print(history.sha(args.result), result['summary'])


if __name__ == '__main__':
    main()
