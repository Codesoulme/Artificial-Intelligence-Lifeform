"""Compare receipt-bounded explanations to separately replayed calendar prefixes."""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json

from scripts import check_spora_roster_corrections as audit
from spora.research_correction_provenance import explain


PIN = '535fe44cddbc0e07914def23cf31c51de3d60efebc56f87719c95060a02de1c4'


def check(row, events):
    audit.verify(row, events)
    book = audit.RepairBook.replay(events, audit.change)
    name = row['names'][int(row['gold'][-1])]
    position = row['gold'].startswith('pos')
    active = 'resolved' if position else 'direct'
    statuses = ['no_source','no_assignment','no_assignment',active,'withdrawn',active,
                'revision_mismatch' if position else active,'no_assignment','source_withdrawn']
    prefixes = [audit.RepairBook.replay(events[:n],audit.change,mode='full') for n in range(1,len(events)+1)]
    for i, event in enumerate(events):
        for cutoff in (audit.DAY, audit.FEEDBACK, audit.LATE):
            last = max(k for k,e in enumerate(events[:i+1]) if e['payload']['request']['observed'] <= cutoff)
            for scope in ('stage','elsewhere'):
                query = scope, row['task'], audit.DAY
                actual = explain(book,*query,through_hash=event['event_hash'],known_by=cutoff)
                replay = explain(prefixes[last],*query,through_hash=events[last]['event_hash'])
                expected = statuses[last] if scope == 'stage' else ('no_source' if last < 2 else 'no_assignment')
                person = name if expected == active else None
                undo = {'withdrawn':'undo','source_withdrawn':'cancel'}.get(expected)
                if actual != replay or (actual.status, actual.person, actual.withdrawal) != (expected,person,undo):
                    raise ValueError('Unexpected historical evidence')
                yield asdict(actual)


def main():
    histories = audit.pinned(audit.ROOT/'corrections.json', PIN)
    results = [r for (_,row,_),events in zip(audit.errors(),histories,strict=True) for r in check(row,events)]
    if len(results) != 648:
        raise ValueError('Missing receipt intersections')
    encoded = json.dumps(results,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
    print(sha256(encoded).hexdigest(), len(results), Counter(r['status'] for r in results))


if __name__ == '__main__':
    main()
