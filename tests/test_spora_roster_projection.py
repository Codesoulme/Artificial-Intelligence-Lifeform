import json
from dataclasses import asdict
from itertools import permutations
import subprocess
import sys
import unittest

from spora.research_bitemporal_repair import RepairBook
from spora.research_roster_projection import (ROSTER, person_value, position_value, read_role,
                                               role_field, roster_value)


D1, D2, D3 = '2026-03-01', '2026-03-02', '2026-03-03'


def change(*_):
    return 'change'


class RosterProjectionTests(unittest.TestCase):
    def setUp(self):
        self.book = RepairBook(change)

    def report(self, event, field, value, observed=D2, on=D1, scope='hall'):
        self.book.submit(event, scope, field, observed, action='report', source='user_statement',
                         effective=on, value=value)
        return self.book.ledger.ledger_head_hash

    def read(self, role='light', on=D1, pin=None, **kwargs):
        return read_role(self.book, 'hall', role, on=on,
                         through_hash=pin if pin is not None else self.book.ledger.ledger_head_hash, **kwargs)

    def history(self):
        self.report('r1', ROSTER, roster_value(['A', 'B']))
        self.report('a1', role_field('light'), position_value('r1', 1))
        self.report('sound', role_field('sound'), person_value('B'))
        self.report('elsewhere', ROSTER, roster_value(['B', 'A']), scope='tent')
        self.report('r2', ROSTER, roster_value(['B', 'A']), D3)
        self.report('a2', role_field('light'), position_value('r2', 1), D3)
        self.report('r3', ROSTER, roster_value(['B', 'A']), D3)
        self.report('a3', role_field('light'), position_value('r3', 2), D3)
        self.book.submit('undo', 'hall', ROSTER, D3, action='withdraw', target='r3', source='user_undo')
        self.book.submit('drop', 'hall', role_field('light'), D3, action='withdraw', target='a3', source='user_undo')
        return self.book.ledger.ledger_events

    def test_revision_does_not_reassign_position(self):
        events = self.history()
        before = json.dumps(events)
        rows = [self.read(pin=e['event_hash']) for e in events]
        self.assertEqual([r.person for r in rows], [None,'A','A','A',None,'B',None,'A',None,None])
        self.assertEqual([r.status for r in rows[4:]], ['revision_mismatch','resolved','revision_mismatch',
                                                     'resolved','no_roster','no_assignment'])
        self.assertEqual((rows[4].assignment, rows[4].referenced, rows[4].visible), ('a1','r1','r2'))
        self.assertEqual(self.read(known_by=D2), rows[3])
        self.assertEqual(self.read(known_by=D3, pin=events[1]['event_hash']), rows[1])
        self.assertEqual(self.read(known_by=D1).status, 'no_assignment')
        self.assertEqual([self.read('sound', pin=e['event_hash']).person for e in events], [None]*2+['B']*8)
        self.assertEqual(json.dumps(events), before)

    def test_fresh_process_rebuilds_each_prefix(self):
        events = self.history()
        code = '''
import json, sys
from dataclasses import asdict
from spora.research_bitemporal_repair import RepairBook
from spora.research_roster_projection import read_role
events = json.load(sys.stdin)
results = []
for n in range(1, len(events)+1):
    book = RepairBook.replay(events[:n], lambda *_: 'change', mode='full')
    for role in ('light', 'sound'):
        results.append(asdict(read_role(book, 'hall', role, on='2026-03-01', through_hash=events[n-1]['event_hash'])))
print(json.dumps(results))
'''
        run = subprocess.run([sys.executable, '-B', '-c', code], input=json.dumps(events),
                             capture_output=True, text=True, timeout=60, check=True)
        self.assertEqual(json.loads(run.stdout), [asdict(self.read(role, pin=e['event_hash']))
                                                 for e in events for role in ('light','sound')])

    def test_arbitrary_positions_and_missing_references(self):
        for i, people in enumerate(permutations(('A', 'B', 'C', 'D'))):
            event = f'roster{i}'
            self.report(event, ROSTER, roster_value(people))
            for pos, person in enumerate(people, 1):
                self.report(f'a{i}-{pos}', role_field('light'), position_value(event, pos))
                self.assertEqual(self.read().person, person)
        self.report('past', role_field('light'), position_value('roster0', 1))
        self.assertEqual(self.read().status, 'revision_mismatch')
        self.report('over', role_field('light'), position_value(event, 5))
        self.assertEqual(self.read().status, 'out_of_range')
        self.report('day2', role_field('light'), position_value(event, 1), on=D2)
        self.assertEqual(self.read(on=D2).status, 'no_roster')

    def test_review_revocation_and_identical_repeats(self):
        self.book = RepairBook(lambda *_: 'uncertain')
        self.report('r1', ROSTER, roster_value(['A','B']))
        self.report('r2', ROSTER, roster_value(['B','A']), on=D2)
        self.report('a2', role_field('light'), position_value('r2', 1), on=D2)
        self.assertEqual(self.read(on=D2).status, 'pending_roster')
        self.book.submit('ok', 'hall', ROSTER, D2, action='review', source='user_confirmation',
                         target='r2', basis='r1', signal='change')
        result = self.read(on=D2)
        self.assertEqual((result.person, result.roster_review), ('B','ok'))
        self.book.submit('cancel', 'hall', ROSTER, D2, action='revoke', source='user_undo', target='ok')
        self.assertEqual(self.read(on=D2).status, 'pending_roster')
        self.report('r3', ROSTER, roster_value(['A','B']), on=D2)
        self.report('a3', role_field('light'), position_value('r3', 2), on=D2)
        self.assertEqual(self.read(on=D2).person, 'B')
        self.report('late', role_field('light'), person_value('A'), D3)
        self.assertEqual(self.read(on=D2).status, 'pending_assignment')

    def test_forward_reference_requires_new_assignment(self):
        pin = self.report('early', role_field('light'), position_value('future', 1))
        self.report('future', ROSTER, roster_value(['A','B']), D3)
        self.assertEqual(self.read(pin=pin).status, 'no_roster')
        self.assertEqual(self.read().status, 'forward_reference')
        self.assertIsNone(self.read().person)
        self.report('confirmed', role_field('light'), position_value('future', 1), D3)
        self.assertEqual(self.read().person, 'A')

    def test_invalid_data(self):
        for bad in ([], ['A','A'], [' X'], [''], 'AB', [True]):
            with self.assertRaises(ValueError):
                roster_value(bad)
        for bad in (0, -1, 1.5, True, '1'):
            with self.assertRaises(ValueError):
                position_value('r', bad)
        self.report('bad', ROSTER, '["A","A"]')
        self.report('a', role_field('light'), position_value('bad', 1))
        with self.assertRaises(ValueError):
            self.read()
        for pin in ('', 'unknown'):
            with self.assertRaises(ValueError):
                self.read(pin=pin)
        self.report('x', role_field('light'), '["position","bad",true]')
        with self.assertRaises(ValueError):
            self.read()
