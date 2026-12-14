"""Cross layout and question independently, swapping only the arrival of two teaching blocks."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import capture_spora_role_pairs as capture
from spora import research_role_views as views
from spora import research_role_stability as stability

prior, audit, torch = capture.prior, capture.audit, capture.torch
GUARD = ROOT/'runs/research/spora-role-stability-features-v2-20261214'
GUARD_PIN = '08743ef29fc155c84048a6d698a37797862579e74b4c439302d3ef844931ae42'
MODES = ('single', 'pooled', 'expanded')
ORDERS = ('alpha', 'beta')


def build_families(old, vectors, training, extra):
    families = {r['question']: {r['question']: x} for r, x in zip(old, vectors, strict=True)
                if r['group'] in ORDERS}
    if training != capture.cases(old)[0]:
        raise ValueError('Unmatched training variant')
    for row, x in zip(training, extra, strict=True):
        family = families[row['source']]
        family[row['question']] = x
    if len(families) != 12 or any(len(v) != 4 for v in families.values()):
        raise ValueError('Incomplete training views')
    return families


def schedule(old, base, anchors, families, guard, order, recorded=None):
    if order not in ORDERS:
        raise ValueError('Unknown schedule')
    groups = ORDERS if order == ORDERS[0] else ORDERS[::-1]
    examples = [r for group in groups for r in old if r['group'] == group]
    book, grants, expected = prior.fixture(examples, recorded)
    plain = {q: family[q] for q, family in families.items()}
    selector = stability.RoleSelection(base, anchors, plain, grants, guard)
    steps, readers, fitted = [], {}, {}
    events = book.ledger.ledger_events
    for n, event in enumerate(events, 1):
        pin, name = event['event_hash'], event['event_id']
        source = prior.RepairBook.replay(events[:n], prior.receipt.distinct, mode='full') if recorded else book
        selector.advance(source, through_hash=pin)
        support = prior.grounded.support_at(source, grants, through_hash=pin)
        oracle = {grants[i].question: (grants[i].label, (grants[i].review_hash,)) for i in expected[name]}
        if support != oracle:
            raise ValueError('Unexpected teaching sources')
        protected = selector.selected['protect']
        if not set(protected.support) <= set(support.items()):
            raise ValueError('Protection kept a revoked source')
        active = tuple(sorted(support))
        if active not in fitted:
            fitted[active] = {m: views.fit_views(base, anchors, families, support, m) for m in MODES}
        current = fitted[active]
        for mode, reader in current.items():
            wanted = {t for q in active for t in (families[q] if mode == 'expanded' else [q])}
            if set(reader.sources) != wanted:
                raise ValueError('Missing or stale derived view')
        steps.append(dict(event=name, pin=pin, active=list(active), kept=sorted(dict(protected.support)),
                          states={k: prior.signature(v) for k, v in current.items()},
                          protected=prior.signature(protected.reader)))
        readers[pin] = dict(current, protect=protected.reader)
    return dict(events=events, steps=steps), readers


def metrics(rows, predictions, parent):
    if not rows or len(rows) % 4 or len(predictions) != len(rows) or len(parent) != len(rows):
        raise ValueError('Expected complete four-view groups')
    correct = [int(p == r['label']) for r, p in zip(rows, predictions, strict=True)]
    layout = wording = robust = consistent = 0
    for start in range(0, len(rows), 4):
        group = rows[start:start+4]
        if (tuple(r['view'] for r in group) != capture.VIEWS or
                len({tuple(r[k] for k in ('group', 'person', 'item', 'pair', 'reverse', 'label')) for r in group}) != 1):
            raise ValueError('Non-equivalent comparison')
        a, b, c, d = predictions[start:start+4]
        layout += int(a != c) + int(b != d)
        wording += int(a != b) + int(c != d)
        consistent += int(a == b == c == d)
        robust += int(all(correct[start:start+4]))
    return dict(correct=sum(correct), by_view=[sum(correct[i::4]) for i in range(4)], robust=robust,
                consistent=consistent, layout=layout, wording=wording,
                lost=[i for i, r in enumerate(rows) if not correct[i] and parent[i] == r['label']],
                identifier_as_count=sum(r['label'] == 0 and p == 1 for r, p in zip(rows, predictions, strict=True)))


def evaluate(rows, queries, runs, banks):
    if [r['group'] for r in rows] != ['first']*288 + ['second']*288:
        raise ValueError('Unexpected test partitions')
    predictions, scores = {}, {}
    for order in ORDERS:
        for step in runs[order]['steps']:
            for mode, reader in banks[order][step['pin']].items():
                key = tuple(prior.signature(reader))
                if key not in predictions:
                    answers = [reader.read(x) for x in queries]
                    predictions[key] = {arm: [p[arm] for p in answers] for arm in ('local', 'nearest')}
    parent = predictions[()]['local']
    for order in ORDERS:
        stages = []
        for step in runs[order]['steps']:
            arms = {}
            for mode, signature in dict(step['states'], protect=step['protected']).items():
                values = predictions[tuple(signature)]
                arms[mode] = values['local']
                if mode != 'protect':
                    arms[mode+'_nearest'] = values['nearest']
            stages.append(arms)
        if any(p != parent for p in stages[-1].values()):
            raise ValueError('Rollback drift')
        scores[order] = {arm: [s[arm] for s in stages] for arm in stages[0]}
    for m in MODES:
        if runs['alpha']['steps'][35]['states'][m] != runs['beta']['steps'][35]['states'][m]:
            raise ValueError('Order-dependent final parameters')
    summary = {}
    for arm in scores['alpha']:
        a, b = (scores[o][arm] for o in ORDERS)
        details = dict(order_flips=sum(x != y for x, y in zip(a[35], b[35], strict=True)))
        for order, series in zip(ORDERS, (a, b), strict=True):
            checks = [metrics(rows, p, parent) for p in series]
            details[order] = dict(full=checks[35], half=checks[17]['correct'],
                                  worst=min(s['correct'] for s in checks[:36]),
                                  most_lost=max(len(s['lost']) for s in checks[:36]),
                                  batches=[metrics(rows[i:i+288], series[35][i:i+288], parent[i:i+288])['correct']
                                           for i in (0, 288)])
        summary[arm] = details
    return dict(parent=metrics(rows, parent, parent), scores=scores, summary=summary)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('features', type=Path)
    cli.add_argument('feature_pin')
    cli.add_argument('root', type=Path)
    cli.add_argument('--verify', metavar='SHA256')
    args = cli.parse_args()
    torch.set_num_threads(2)
    result, path = args.root/'result.json', args.root/'choices.json'
    saved = audit.pinned_json(result, args.verify) if args.verify else None
    choices = audit.pinned_json(path, saved['choices']) if saved else None
    old, vectors, weights = prior.restore()
    manifest, extra, queries = capture.load(args.features, args.feature_pin, old, vectors)
    guard_rows, guard_x = capture.previous.load(GUARD, GUARD_PIN, old, vectors)
    guard = [(x, r['label']) for x, r in zip(guard_x, guard_rows, strict=True) if r['group'] == 'guard']
    anchors = torch.stack([x for x, r in zip(vectors, old, strict=True) if r['group'] == 'anchor'])
    families = build_families(old, vectors, manifest['training'], extra)
    runs, banks = {}, {}
    for order in ORDERS:
        recorded = choices['runs'][order]['events'] if choices else None
        runs[order], banks[order] = schedule(old, weights['0.refit'], anchors, families, guard, order, recorded)
    paths = [Path(__file__), Path(views.__file__), Path(stability.__file__), Path(prior.grounded.__file__)]
    spec = dict(runs=runs, features=args.feature_pin, guard=GUARD_PIN, synthetic=True, publishable=False,
                sources={p.name: audit.digest(p.read_bytes().replace(b'\r\n', b'\n')) for p in paths})
    if not saved:
        args.root.mkdir(exist_ok=False)
        capture.save(path, spec)
    elif spec != choices:
        raise ValueError('Training state drift')
    pin = audit.sha(path)
    print('choices', pin, flush=True)
    report = evaluate(manifest['tests'], queries, runs, banks)
    report['choices'] = pin
    if audit.sha(path) != pin or (saved and saved != report):
        raise ValueError('Score or selection drift')
    if not saved:
        capture.save(result, report)
    print('result', audit.sha(result), 'parent', report['parent'])
    for arm, details in report['summary'].items():
        for order in ORDERS:
            d = details[order]
            full = d['full'].copy()
            full['lost'] = len(full['lost'])
            print(arm, order, full, d['batches'], d['half'], d['worst'], d['most_lost'], details['order_flips'])


if __name__ == '__main__':
    main()
