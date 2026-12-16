import unittest

from scripts import check_spora_roster_corrections as audit
from spora.research_correction_provenance import explain


class Provenance(unittest.TestCase):
    def setUp(self):
        row = dict(names=['A','B'], task='entry', record='first', gold='pos0')
        self.book = audit.build(row)
        self.events = self.book.ledger.ledger_events

    def read(self, i, known_by=None, scope='stage', on=audit.DAY):
        return explain(self.book, scope, 'entry', on, through_hash=self.events[i]['event_hash'], known_by=known_by)

    def test_receipt_and_calendar_intersection(self):
        self.assertEqual(self.read(2).status, 'no_assignment')
        self.assertEqual(self.read(3).person, 'A')
        undo = self.read(4)
        self.assertEqual((undo.status, undo.assignment, undo.withdrawal), ('withdrawn','fix','undo'))
        self.assertIsNone(undo.person)
        self.assertEqual(self.read(4,audit.DAY), self.read(2))
        self.assertEqual(self.read(4,audit.LATE), undo)
        self.assertEqual(self.read(8,audit.FEEDBACK), self.read(5))
        self.assertEqual(self.read(4,scope='elsewhere').status,'no_assignment')
        self.assertEqual(self.read(8,on=audit.FEEDBACK).status,'no_source')

    def test_replacement_and_source_withdrawal(self):
        expired = self.read(6)
        self.assertEqual((expired.status, expired.referenced, expired.visible),
                         ('revision_mismatch','roster','order'))
        self.assertIsNone(expired.person)
        self.assertNotEqual(expired.source, self.read(7).source)
        self.assertEqual(self.read(7).status,'no_assignment')
        cancelled = self.read(8)
        self.assertEqual((cancelled.status, cancelled.source, cancelled.withdrawal),
                         ('source_withdrawn',self.read(7).source,'cancel'))
        self.assertIsNone(cancelled.assignment)
        with self.assertRaises(ValueError):
            explain(self.book, 'stage', 'entry', audit.DAY, through_hash='absent')

    def test_only_latest_withdrawal_and_no_revival(self):
        book = audit.RepairBook.replay(self.events[:6], audit.change)
        pin = self.events[5]['event_hash']
        source = audit.review.source_at(book,'stage','entry',audit.DAY,through_hash=pin)
        end = audit.review.withdraw(book,source,'undo2',audit.LATE,through_hash=pin,target='renew')
        answer = explain(book,'stage','entry',audit.DAY,through_hash=end)
        self.assertEqual((answer.assignment,answer.withdrawal,answer.person),('renew','undo2',None))
        self.assertEqual(explain(book,'stage','entry',audit.DAY,through_hash=end,
                                 known_by=audit.FEEDBACK),self.read(5))
