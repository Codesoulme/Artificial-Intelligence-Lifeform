"""Isolated removable date-role readout over a frozen DeepSeek prefix."""
import argparse
from pathlib import Path
import re

from scripts import probe_spora_role_layers as encoder
from spora import research_bitemporal_repair as repair
from spora import research_evidence_owner as owner
from spora import research_version_timeline as timeline
from spora.event_ledger import digest

torch, sha, read, save = encoder.torch, encoder.sha, encoder.read, encoder.save
DATA = encoder.ROOT/'data/spora-cutoff-roles-v1.json'
OLD = encoder.ROOT/'runs/research/spora-role-semantics-v1-20261215'
CONTROL = '1412075c7ad23995a9c3d73544f95a2bde3650e1e21bd546f5aae159dc60d582'
FACT = '2026-05-02'
CUTOFFS = ('2026-05-03', '2026-05-05', '2026-05-07')
EXPECTED = ('missing', 'initial', 'revision')


def inputs():
    data = read(DATA)
    if {k: len(v) for k, v in data.items()} != dict(seed=4, added=4, holdout=4, regression=2):
        raise ValueError('Unexpected splits')
    rows = []
    for split, frames in data.items():
        for triple in frames:
            if len(triple) != 3:
                raise ValueError('Expected three contrasts')
            for label, pattern in enumerate(triple):
                if (pattern.count('{a}') != 1 or pattern.count('{b}') != 1 or
                        pattern.index('{a}') > pattern.index('{b}')):
                    raise ValueError('Expected two ordered dates')
                rows.append((split, pattern.format(a='甲日', b='乙日'), label, pattern))
    if len({r[1] for r in rows}) != len(rows):
        raise ValueError('Repeated frame')
    return rows


def book_fixture():
    book = repair.RepairBook(lambda *_: 'change')
    for key, observed, value in [('initial', '2026-05-04', '27'), ('revision', '2026-05-06', '18')]:
        book.submit(key, 'x', 'count', observed, effective=FACT, value=value,
                    source='user_statement', action='report')
    return book


def lookup(book, dates, role):
    if role == 2:
        return 'unresolved'
    row = book.observation('x', 'count', on=dates[1-role], known_by=dates[role],
                           through_hash=book.ledger.ledger_head_hash)
    return row.event if row else 'missing'


def rule(text, dates):
    query = timeline.parse_version_query(text)
    if not query or query.kind != 'as_of' or not query.known_by:
        return 2
    return next((i for i in (0, 1) if query.known_by.isoformat() == dates[i]
                 and query.coordinate.isoformat() == dates[1-i]), 2)


def metrics(rows, predictions):
    book = book_fixture()
    results = {}
    for (split, masked, label, pattern), predicted in zip(rows, predictions, strict=True):
        state = results.setdefault(split, dict(correct=0, wrong_role=0, skipped=0, false_selection=0,
                                               missing=0, initial=0, revision=0, triples=0, choices=[]))
        choices = []
        for cutoff, expected in zip(CUTOFFS, EXPECTED, strict=True):
            dates = (cutoff, FACT) if label == 0 else (FACT, cutoff)
            text = pattern.format(a=dates[0], b=dates[1])
            if re.sub(r'\d{4}-\d{2}-\d{2}', lambda m: '甲日' if m[0] == dates[0] else '乙日', text) != masked:
                raise ValueError('Mask changed with calendar')
            choice = rule(text, dates) if predicted is None else predicted
            choices.append(choice)
            if label != 2:
                if lookup(book, dates, label) != expected:
                    raise ValueError('Unexpected book state')
                # A swapped address that also misses is not a successful lookup.
                state[expected] += int(choice == label and lookup(book, dates, choice) == expected)
        if len(set(choices)) != 1:
            raise ValueError('Date-dependent role')
        state['choices'].append(choice)
        state['correct'] += int(choice == label)
        state['false_selection'] += int(label == 2 and choice != 2)
        state['skipped'] += int(label != 2 and choice == 2)
        state['wrong_role'] += int(label != 2 and choice == 1-label)
        if label == 2:
            state['triples'] += int(state['choices'][-3:] == [0, 1, 2])
    return results


def evaluate(rows, bank):
    if list(bank) != [r[1] for r in rows]:
        raise ValueError('Feature order mismatch')
    x = torch.stack(list(bank.values()))
    results = {'rule': metrics(rows, [None]*len(rows))}
    for name, active in [('seed', ('seed',)), ('updated', ('seed', 'added')), ('withdrawn', ('seed',))]:
        keep = [i for i, row in enumerate(rows) if row[0] in active]
        head = owner.fit_roles(x[keep], [rows[i][2] for i in keep])
        predictions = (x @ head).argmax(1).tolist()
        results[name] = dict(weights=digest(head.numpy().tobytes()), shape=list(head.shape),
                             metrics=metrics(rows, predictions))
        if name == 'updated':
            nearest = (x @ x[keep].T).argmax(1).tolist()
            results['nearest'] = metrics(rows, [rows[keep[i]][2] for i in nearest])
    if results['seed'] != results['withdrawn']:
        raise ValueError('Rollback drift')
    return results


def plan():
    files = [Path(__file__), DATA, Path(owner.__file__), Path(timeline.__file__), Path(repair.__file__),
             encoder.ROOT/'spora/calendar_history.py', Path(encoder.__file__), Path(encoder.loader.__file__),
             Path(encoder.study.__file__), Path(encoder.prior.review.audit.__file__),
             *(encoder.loader.MODEL/f for f in ('config.json', 'tokenizer.json', 'tokenizer_config.json'))]
    if sha(OLD/'features.json') != CONTROL or sha(OLD/'features.pt') != read(OLD/'features.json')['features']:
        raise ValueError('Unverified control')
    return dict(control=CONTROL, model=encoder.loader.WEIGHT_SHA, view='14:mean',
                files={p.name: sha(p) for p in files}, synthetic=True,
                decision='Exploratory only. Require all holdout and regression triples before generation. '
                         'One ridge head, 12 + 12 examples, no tuning. Compare parser and nearest.')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--encode')
    action.add_argument('--evaluate')
    action.add_argument('--verify')
    args = cli.parse_args()
    torch.set_num_threads(2)
    root = args.root
    spec, folder, output = root/'plan.json', root/'bank', root/'result.json'
    binding, rows = plan(), inputs()
    if args.prepare:
        root.mkdir(exist_ok=False)
        save(spec, binding)
        print('Plan', sha(spec))
        return
    if read(spec) != binding:
        raise ValueError('Changed plan')
    if args.encode:
        if sha(spec) != args.encode or folder.exists():
            raise ValueError('Fresh matching plan required')
        old = torch.load(OLD/'features.pt', map_location='cpu', weights_only=True)
        controls = list(old)[:12]
        if len(controls) != 12 or any(r[1] in old for r in rows):
            raise ValueError('Missing or overlapping controls')
        groups = dict(reference=[(s, None) for s in controls], cases=[(r[1], None) for r in rows])
        features = encoder.encode(groups, {s: old[s] for s in controls})
        bank = {r[1]: v.clone() for r, v in zip(rows, features[12:, encoder.CONTROL], strict=True)}
        if plan() != binding or sha(encoder.loader.MODEL/'model.safetensors') != binding['model']:
            raise ValueError('Sources changed')
        folder.mkdir(exist_ok=False)
        torch.save(bank, folder/'features.pt')
        save(folder/'features.json', dict(features=sha(folder/'features.pt'), checked=len(controls),
                                          peak=torch.cuda.max_memory_allocated()))
        save(root/'manifest.json', dict(plan=args.encode, features=sha(folder/'features.json')))
        print('Manifest', sha(root/'manifest.json'))
        return
    if args.verify and sha(output) != args.verify:
        raise ValueError('Changed result')
    manifest = args.evaluate or read(output)['manifest']
    if (sha(root/'manifest.json') != manifest or
            read(root/'manifest.json') != dict(plan=sha(spec), features=sha(folder/'features.json')) or
            read(folder/'features.json')['features'] != sha(folder/'features.pt')):
        raise ValueError('Unverified features')
    bank = torch.load(folder/'features.pt', map_location='cpu', weights_only=True)
    result = dict(manifest=manifest, results=evaluate(rows, bank))
    if args.verify:
        if read(output) != result:
            raise ValueError('Replay drift')
        print('Verified')
    else:
        save(output, result)
    for name, arm in result['results'].items():
        print(name, {k: m['correct'] for k, m in arm.get('metrics', arm).items()})
    print('Result', sha(output))


if __name__ == '__main__':
    main()
