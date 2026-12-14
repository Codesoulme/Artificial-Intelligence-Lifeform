"""Measure downstream repair after a delayed first-pair review on frozen development streams."""

from dataclasses import asdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_dated_transfer as dated
from scripts.run_spora_revision_pairs import file_sha256, read, save
from spora import research_bitemporal_repair as repair
from spora.research_revision_ledger import verify_ledger_segments, write_ledger_segment
import torch


SOURCE = ROOT / 'runs/research/spora-dated-transfer-v1-20261214'
PIN = 'ab36af9e24b442a2b12d45b895f092334edc7c2140739019703d5aaf99d4e85f'
MODES = ('target_only', 'local', 'full')
REVIEW_DAY = '2025-06-01'


def sources():
    if file_sha256(SOURCE / 'result.json') != PIN:
        raise ValueError('Unknown prior result')
    results = read(SOURCE / 'result.json')
    for key in ('manifest', 'histories'):
        if file_sha256(SOURCE / (key + '.json')) != results[key]:
            raise ValueError('Changed prior artifacts')
    manifest = read(SOURCE / 'manifest.json')
    inputs, episodes, heads, packet, model = dated.setup()
    if inputs != manifest['inputs']:
        raise ValueError('Historical sources changed')
    matrices = {}
    for style in dated.STYLES:
        path = SOURCE / (style + '.pt')
        if file_sha256(path) != manifest['hashes'][style]:
            raise ValueError('Feature drift')
        matrices[style] = dated.audit.load(path)
    predictions = dated.decisions(dated.comparisons(episodes), matrices, model, heads, packet)
    return episodes, manifest, predictions


def simulate(episodes, scorer, arm, manifest, histories, dates):
    books = {m: repair.RepairBook(scorer, mode=m) for m in MODES}
    previous = manifest['streams'][arm]
    log = verify_ledger_segments([previous['segment']], SOURCE / arm)
    old = dated.ScopedAliasTrace.replay(log['events'])
    for event, stamp in zip(log['events'], previous['dates'], strict=True):
        r = event['payload']['request']
        if stamp['hash'] != event['event_hash'] or stamp['event'] != event['event_id']:
            raise ValueError('Changed calendar')
        for book in books.values():
            book.submit(stamp['event'], r['entity'], r['relation'], stamp['observed'], source='user_statement',
                        action='report', effective=stamp['effective'], value=r['value'])
    for i, (name, field, _, _) in enumerate(episodes):
        for book in books.values():
            initial = [v.value for v in book.history(name, field)]
            if initial != histories[i]['history'] or initial != [v.value for v in old.history[name, field]]:
                raise ValueError('Failed to reconstruct historical decisions')
    before = {m: b.comparisons for m, b in books.items()}
    # Provide the first label for everyone, never select failures or reveal the second answer.
    for i, (name, field, _, sequence) in enumerate(episodes):
        for book in books.values():
            book.submit(f'{i}:feedback', name, field, REVIEW_DAY, action='review', source='user_confirmation',
                        target=f'{i}:1', basis=f'{i}:0', signal='alias' if sequence[0] == sequence[1] else 'change')
        if books['local'].view(name, field) != books['full'].view(name, field):
            raise ValueError('Repair differs from full recomputation')
    output = {}
    for mode, book in books.items():
        evaluated = []
        for i, (name, field, values, sequence) in enumerate(episodes):
            for query in histories[i]['trajectory']:
                rows = book.history(name, field, as_of=query['day'], known_by=query['known'])
                if (rows[-1].value if rows else None) != query['actual']:
                    raise ValueError('Historical knowledge changed')
            expected = [values[0], values[sequence.index('B')]]
            history = [r.value for r in book.history(name, field)]
            expected_days = [dates[0][0], dates[sequence.index('B')][0]]
            correct = history == expected and [r.effective for r in book.history(name, field)] == expected_days
            evaluated.append(dict(subject=name, before=histories[i]['correct'], after=correct, expected=expected,
                                  actual=history, decisions=[asdict(r) for r in book.view(name, field)]))
        output[mode] = dict(correct=sum(r['after'] for r in evaluated), before=sum(r['before'] for r in evaluated),
                            recovered=sum(not r['before'] and r['after'] for r in evaluated),
                            lost=sum(r['before'] and not r['after'] for r in evaluated),
                            additional_lookups=book.comparisons - before[mode], cases=evaluated)
    return output, books['local']


def run(root):
    episodes, manifest, predictions = sources()
    root.mkdir(exist_ok=False)
    histories = read(SOURCE / 'histories.json')
    dates = read(dated.DATA)['dates']
    summary, details, segments = {}, {}, {}
    for arm, signals in predictions.items():
        table = {((name, field), values[a], values[b]): signals[i * 3 + j]
                 for i, (name, field, values, _) in enumerate(episodes) for j, (a, b) in enumerate(dated.PAIRS)}
        def scorer(key, a, b):
            return table[key, a, b]
        result, local = simulate(episodes, scorer, arm, manifest, histories[arm], dates)
        details[arm] = {m: row.pop('cases') for m, row in result.items()}
        summary[arm] = result
        segments[arm] = write_ledger_segment(root / arm, local.ledger.ledger_events)
        print(arm, result['local']['before'], [(m, x['correct'], x['lost'], x['additional_lookups']) for m, x in result.items()])
    save(root / 'comparisons.json', details)
    save(root / 'result.json', dict(parent=PIN, script=file_sha256(__file__), module=file_sha256(repair.__file__),
         comparisons=file_sha256(root / 'comparisons.json'), summary=summary, segments=segments,
         synthetic=True, publishable=False, diagnostic_only=True))


if __name__ == '__main__':
    torch.set_num_threads(2)
    run(Path(sys.argv[1]).resolve())
