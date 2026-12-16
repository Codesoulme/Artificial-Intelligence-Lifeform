"""Cross frozen date predictions with host receipts captured before each synthetic append."""
import argparse
from dataclasses import asdict
from pathlib import Path

from scripts import probe_spora_date_fallback as parent
from spora import research_receipt_view as view
from spora import research_revision_ledger, research_revision_state, research_version_timeline

study, trial = parent.study, parent.trial
read, save, sha = parent.read, parent.save, parent.sha
SOURCE = study.ROOT/'runs/research/spora-date-fallback-v1-20261216'
PIN = '7c966d42facbd49d37a797c5ef52e572e09aca8513954ca4bd93a4fdf920be58'


def plan():
    manifest = read(SOURCE/'manifest.json')
    if (sha(SOURCE/'result.json') != PIN or read(SOURCE/'result.json')['manifest'] != sha(SOURCE/'manifest.json')
            or manifest['features'] != sha(SOURCE/'features.pt') or manifest['plan'] != sha(SOURCE/'plan.json')
            or read(SOURCE/'plan.json') != parent.plan()):
        raise ValueError('Changed frozen study')
    modules = (view, research_revision_state, research_revision_ledger, research_version_timeline,
               trial.spans.base.repair, trial, study)
    return dict(parent=PIN, script=sha(Path(__file__)), modules={m.__name__: sha(Path(m.__file__)) for m in modules},
                synthetic=True, decision='Freeze guard_local. Cross every read with every host snapshot. '
                'Require exact live replay with changed suffixes, including missing and withdrawn reports; '
                'compare head and calendar controls. Audit wrong intent separately. No promotion.')


def change(*_):
    return 'change'


def queries():
    frozen = read(SOURCE/'result.json')['fresh']['guard_local']
    for group in study.FRESH:
        block = frozen['metrics'][group]
        for i, (roles, intent) in enumerate(zip(block['roles'], block['intent'], strict=True)):
            target = trial.ROLES[i % 4]
            for j, (days, expected, early) in enumerate(study.checks(target)):
                yield dict(group=group, row=i, test=j, days=list(days), roles=roles, intent=intent,
                           expected=list(expected), early=early, target=list(target), kind=trial.INTENTS[i % 4],
                           previous=frozen['calendar'][group]['reads'][i][j])


def run_reads(book, cases):
    return [list(trial.evidence(book, row['days'], tuple(row['roles']), row['intent'])) for row in cases]


def stream(name):
    yield 'initial', '2026-05-04', trial.FACT, '27'
    if name == 'calendar':
        yield 'revision', '2026-05-06', trial.FACT, '18'
        yield 'other', trial.LATE, trial.OTHER, '31'
        yield 'withdraw', '2026-05-08', None, 'revision'
    elif name == 'intraday':
        yield 'other', trial.EARLY, trial.OTHER, '31'
        yield 'revision', trial.EARLY, trial.FACT, '18'
        yield 'withdraw', trial.EARLY, None, 'revision'
        yield 'return', trial.EARLY, trial.FACT, '46'
    else:
        raise ValueError('Unexpected stream')


def append(book, event, observed, day, value):
    if day is None:
        book.submit(event, 'x', 'count', observed, action='withdraw', source='user_undo', target=value)
    else:
        book.submit(event, 'x', 'count', observed, action='report', source='user_statement',
                    effective=day, value=value)


def capture(name, cases):
    book = view.RepairBook(change)
    snapshots = []

    def record(day):
        pin = view.ReadReceipt.capture(book)
        # The legacy reader passes '' as a receipt before the first event, which is
        # not an event hash. An empty register has no evidence at any address.
        if pin.count:
            live = run_reads(book, cases)
        else:
            live = [[None] * (1 if q['intent'] == 0 else 2)
                    if parent.compatible(q['roles'], q['intent']) else [] for q in cases]
        snapshots.append(dict(pin=asdict(pin), day=day, live=live))

    record(trial.OTHER)
    for entry in stream(name):
        append(book, *entry)
        record(entry[1])
    return dict(events=book.ledger.all_ledger_events(), snapshots=snapshots)


def contrast(actual, reference):
    pairs = list(zip(actual, reference, strict=True))
    return dict(reads=len(pairs), attempted=sum(bool(a) for a, _ in pairs),
                different=sum(a != b for a, b in pairs),
                missing=sum(None in b for _, b in pairs), missing_changed=sum(None in b and a != b for a, b in pairs),
                nonempty=sum(bool(b) and None not in b for _, b in pairs),
                nonempty_changed=sum(bool(b) and None not in b and a != b for a, b in pairs))


def evaluate(name, experiment, cases):
    events = experiment['events']
    snapshots = experiment['snapshots']
    expected = list(stream(name))
    full = view.RepairBook.replay(events, change, mode='full')
    latest = run_reads(full, cases)
    if name == 'calendar' and latest != [q['previous'] for q in cases]:
        raise ValueError('Original time reads changed')
    if len(snapshots) != len(expected)+1 or len(events) != len(expected):
        raise ValueError('Incomplete timeline')
    results = []
    for idx, record in enumerate(snapshots):
        pin = view.ReadReceipt(**record['pin'])
        day = record['day']
        if pin.count != idx or day != (expected[idx-1][1] if idx else trial.OTHER):
            raise ValueError('Unexpected host boundary')
        live = record['live']
        date_only = view.ObservationView(events, change, receipt=view.ReadReceipt.capture(full), known_by=day)
        pinned = view.ObservationView(events, change, receipt=pin)
        # An unrelated history after the same prefix must not change any prior evidence.
        branch = pin.restore(events, change)
        append(branch, 'late-replacement', day, trial.FACT, '99')
        append(branch, 'later-undo', day, None, 'late-replacement')
        altered = view.ObservationView(branch.ledger.ledger_events, change, receipt=pin)
        if run_reads(pinned, cases) != live or run_reads(altered, cases) != live:
            raise ValueError('Pinned evidence changed')
        results.append(dict(count=idx, day=day, head=contrast(latest, live),
                            day_only=contrast(run_reads(date_only, cases), live),
                            pinned=contrast(run_reads(pinned, cases), live)))
    return results


def ticket(experiment, cases):
    # The same two questions are asked at EVERY host position, not routed by their gold dates.
    selected = [q for q in cases if q['group'] == 'new_plain' and q['row'] == 16 and q['early']]
    if len(selected) != 2 or any((q['roles'], q['intent']) != ([1, 1], 1) for q in selected):
        raise ValueError('Missing frozen counterexample')
    matrix = []
    for record in experiment['snapshots']:
        book = view.ObservationView(experiment['events'], change, receipt=view.ReadReceipt(**record['pin']))
        got = run_reads(book, selected)
        # Diagnostic only: what would correct parsing return under this same external limit?
        oracle = run_reads(book, [dict(q, roles=q['target'], intent=q['kind']) for q in selected])
        matrix.append(dict(count=record['pin']['count'], predicted=got, correct_parse=oracle))
    if (matrix[0]['predicted'] != [[None, None], [None, None]]
            or matrix[1]['predicted'] != [[None, 'initial'], [None, 'initial']]
            or matrix[-1]['predicted'] != [['other', 'revision'], [None, 'revision']]
            or matrix[-1]['correct_parse'] != [q['expected'] for q in selected]):
        raise ValueError('Counterexample changed')
    return matrix


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--run')
    mode.add_argument('--verify')
    args = cli.parse_args()
    parent.torch.set_num_threads(6)
    binding = plan()
    cases = list(queries())
    if len(cases) != 192:
        raise ValueError('Incomplete prediction matrix')
    spec, data, output = (args.root/p for p in ('plan.json', 'history.json', 'result.json'))
    if args.prepare:
        args.root.mkdir(exist_ok=False)
        save(spec, binding)
        print('Plan', sha(spec))
        return
    if read(spec) != binding:
        raise ValueError('Changed plan')
    names = ('calendar', 'intraday')
    if args.run is not None:
        if args.run != sha(spec) or data.exists() or output.exists():
            raise ValueError('Expected fresh matching plan')
        save(data, {name: capture(name, cases) for name in names})
    elif sha(output) != args.verify or read(output)['history'] != sha(data):
        raise ValueError('Changed result or history')
    histories = read(data)
    results = {name: evaluate(name, histories[name], cases) for name in names}
    if not any(s['day_only']['different'] for s in results['intraday']):
        raise ValueError('No same-day positive control')
    result = dict(plan=sha(spec), history=sha(data), results=results, ticket=ticket(histories['calendar'], cases))
    if plan() != binding:
        raise ValueError('Changed sources')
    if args.verify is not None:
        if read(output) != result:
            raise ValueError('Changed replay')
        print('Verified')
    else:
        save(output, result)
    print('Result', sha(output))
    for name, rows in results.items():
        for arm in ('head', 'day_only', 'pinned'):
            print(name, arm, {key: sum(row[arm][key] for row in rows) for key in rows[0][arm]})
    print('Ticket', result['ticket'])


if __name__ == '__main__':
    main()
