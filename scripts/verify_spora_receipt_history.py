"""Test receipt reads against historical decisions, not new model predictions."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spora.event_ledger import digest
from spora.research_bitemporal_repair import RepairBook
from spora.research_revision_ledger import verify_ledger_segments

OLD = ROOT/'runs/research/spora-repair-v1-20261214'
PARENT = ROOT/'runs/research/spora-dated-transfer-v1-20261214'
PIN = 'f6e09944cd4b9e7c4830202e1c91530b033c395023e1b043ba61a0e16deedac9'


def pinned(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f'Changed artifact: {path.name}')
    return json.loads(raw)


def decisions(events, comparisons):
    # The dated parent recorded the original comparisons. Later receipts can
    # change a predecessor, so include the locally recomputed pairs as well.
    requests = {e['event_id']: e['payload']['request'] for e in events}
    table = {}

    def register(event, basis, signal):
        a, b = requests[basis], requests[event]
        key = a['entity'], a['relation']
        if key != (b['entity'], b['relation']) or signal not in ('change','alias','uncertain'):
            raise ValueError('Invalid decision scope')
        edge = key, a['value'], b['value']
        if table.setdefault(edge, signal) != signal:
            raise ValueError('Inconsistent historical decision')

    for event, request in requests.items():
        if request['reference'] is not None:
            register(event, request['reference'], request['signal'])
    for case in comparisons:
        for row in case['decisions']:
            if row['basis'] is not None and row['review'] is None:
                register(row['event'], row['basis'], row['signal'])
    return lambda key, a, b: table[key,a,b]


def compare(events, scorer):
    keys = {(r['entity'],r['field']) for r in (e['payload']['request'] for e in events)}
    restored = RepairBook.replay(events, scorer, mode='full')
    prefix = RepairBook(scorer, mode='full')
    changed = 0
    for event in events:
        request = event['payload']['request']
        prefix.submit(event['event_id'], **request)
        for key in keys:
            saved = restored.view(*key, through_hash=event['event_hash'])
            if saved != prefix.view(*key):
                raise ValueError('Receipt query includes an unseen event or loses an earlier event')
            changed += int(saved != restored.view(*key, known_by=request['observed']))
    return dict(events=len(events), reads=len(keys)*len(events), end_of_day_different=changed)


def main():
    result = pinned(OLD/'result.json', PIN)
    reports = pinned(OLD/'comparisons.json', result['comparisons'])
    parent = pinned(PARENT/'result.json', result['parent'])
    manifest = pinned(PARENT/'manifest.json', parent['manifest'])
    if not set(result['segments']) == set(manifest['streams']) == set(reports):
        raise ValueError('Different historical arms')
    summaries = {}
    for arm, segment in result['segments'].items():
        old = verify_ledger_segments([manifest['streams'][arm]['segment']], PARENT/arm)['events']
        events = verify_ledger_segments([segment], OLD/arm)['events']
        summaries[arm] = compare(events, decisions(old, reports[arm]['local']))
    print(json.dumps(summaries))
    print({k:sum(r[k] for r in summaries.values()) for k in ('events','reads','end_of_day_different')})


if __name__ == '__main__':
    main()
