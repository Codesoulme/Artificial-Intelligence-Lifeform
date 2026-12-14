"""Select on guard examples before measuring regressions on the two new evaluation groups."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import capture_spora_role_stability as capture
from spora import research_role_stability as stability

prior, audit, torch = capture.prior, capture.audit, capture.torch
HISTORY = ROOT/'runs/research/spora-grounded-roles-v2-20261214/result.json'
PIN = 'c459879c57b1282a119567f9308d13425962faa72f96a2e950aa90eade247148'
save = capture.receipt.readout.short.save


def select(old, vectors, tensors, guard, history, *, isolated):
    book, grants, expected = prior.fixture(old, history['events'])
    features = {r['question']: x for r, x in zip(old, vectors, strict=True) if r['group'] in ('alpha', 'beta')}
    anchors = torch.stack([x for r, x in zip(old, vectors, strict=True) if r['group'] == 'anchor'])
    selector = stability.RoleSelection(tensors['0.refit'], anchors, features, grants, guard)
    entries, readers = [], {((), 0.): selector.parent.reader}
    for n, (event, previous) in enumerate(zip(history['events'], history['steps'], strict=True), 1):
        source = prior.RepairBook.replay(history['events'][:n], capture.receipt.distinct, mode='full') if isolated else book
        reset = selector.advance(source, through_hash=event['event_hash'])
        active = expected[event['event_id']]
        decisions = {}
        for policy, trial in selector.selected.items():
            support = dict(trial.support)
            ids = tuple(i for i, g in enumerate(grants) if g.question in support)
            signature = prior.signature(trial.reader)
            if (not set(ids) <= set(active) or len(ids) != len(support)
                    or any(support[grants[i].question] != (grants[i].label, (grants[i].review_hash,)) for i in ids)):
                raise ValueError('Stale source in selected reader')
            if policy == 'direct' and (ids != active or signature != previous['state']):
                raise ValueError('Direct reader differs from the historical baseline')
            other = readers.setdefault((ids, trial.scale), trial.reader)
            if prior.signature(other) != signature:
                raise ValueError('Inconsistent trial identity')
            decisions[policy] = dict(ids=list(ids), scale=trial.scale, correct=sorted(trial.correct), state=signature)
        entries.append(dict(receipt=selector.receipt, event=event['event_id'], reset=reset, decisions=decisions))
    return entries, readers


def measure(entries, readers, queries, labels, reference=None):
    if len(queries) != len(labels) or not labels:
        raise ValueError('Empty or unmatched evaluation')
    predictions = {key: [reader.read(x)['local'] for x in queries] for key, reader in readers.items()}
    parent = predictions[(), 0.]

    def lost(before, after):
        return [i for i, (a, b, y) in enumerate(zip(before, after, labels, strict=True)) if a == y and b != y]

    results = {}
    for policy in stability.POLICIES:
        steps = []
        last = parent
        for i, entry in enumerate(entries):
            decision = entry['decisions'][policy]
            current = predictions[tuple(decision['ids']), decision['scale']]
            if reference is not None and policy == 'direct' and current != reference[i]['predictions']:
                raise ValueError('Old prediction drift')
            steps.append(dict(correct=sum(a == y for a, y in zip(current, labels, strict=True)),
                              lost=lost(parent, current), gained=lost(current, parent),
                              dropped=lost(last, current), predictions=current))
            last = current
        if last != parent:
            raise ValueError('Final rollback drift')
        results[policy] = steps
    return results


def summary(results, entries):
    result = {}
    for name, arms in results.items():
        result[name] = {}
        for policy, steps in arms.items():
            for entry, step in zip(entries, steps, strict=True):
                if name == 'guard':
                    correct = entry['decisions'][policy]['correct']
                    if len(correct) != step['correct']:
                        raise ValueError('Selection and evaluation disagree')
                    if policy in ('protect', 'scaled') and (step['lost'] or (not entry['reset'] and step['dropped'])):
                        raise ValueError('Selection invariant failed')
            result[name][policy] = dict(parent=steps[0]['correct'], full=steps[35]['correct'],
                                        full_lost=len(steps[35]['lost']), worst=min(s['correct'] for s in steps),
                                        max_lost=max(len(s['lost']) for s in steps),
                                        ever_lost=len({j for s in steps for j in s['lost']}),
                                        max_drop=max(len(s['dropped']) for s in steps[:36]),
                                        changed=sum(bool(e['decisions'][policy]['ids']) for e in entries))
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('features', type=Path)
    cli.add_argument('feature_pin')
    cli.add_argument('root', type=Path)
    cli.add_argument('--verify', metavar='SHA256')
    args = cli.parse_args()
    torch.set_num_threads(2)
    path, selection = args.root/'result.json', args.root/'choices.json'
    saved = audit.pinned_json(path, args.verify) if args.verify else None
    history = audit.pinned_json(HISTORY, PIN)
    old, vectors, weights = prior.restore()
    rows, inputs = capture.load(args.features, args.feature_pin, old, vectors)
    guard = [(x, r['label']) for r, x in zip(rows, inputs, strict=True) if r['group'] == 'guard']
    entries, readers = select(old, vectors, weights, guard, history, isolated=bool(args.verify))
    paths = [Path(__file__), Path(stability.__file__), Path(prior.grounded.__file__)]
    plan = dict(history=PIN, features=args.feature_pin, synthetic=True, publishable=False, entries=entries,
                code={p.name: audit.digest(p.read_bytes().replace(b'\r\n', b'\n')) for p in paths})
    if args.verify:
        if audit.pinned_json(selection, saved['selection']) != plan:
            raise ValueError('Selection drift')
    else:
        args.root.mkdir(exist_ok=False)
        save(selection, plan)
    pin = audit.sha(selection)
    print('selection', pin, flush=True)
    results = {}
    for group in ('guard', 'first', 'second'):
        x, y = zip(*[(x, r['label']) for r, x in zip(rows, inputs, strict=True) if r['group'] == group])
        results[group] = measure(entries, readers, x, y)
    x, y = zip(*[(x, r['label']) for r, x in zip(old, vectors, strict=True) if r['group'] in ('first', 'second')])
    results['development'] = measure(entries, readers, x, y, reference=history['steps'])
    report = dict(selection=pin, results=results, summary=summary(results, entries))
    if audit.sha(selection) != pin:
        raise ValueError('Selection changed during evaluation')
    if args.verify:
        if saved != report:
            raise ValueError('Score drift')
    else:
        save(path, report)
    print('result', audit.sha(path))
    for name, group in report['summary'].items():
        for arm, metrics in group.items():
            print(name, arm, metrics)


if __name__ == '__main__':
    main()
