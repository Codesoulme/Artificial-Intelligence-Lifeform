import unittest

from scripts import check_spora_roster_corrections as audit
from spora import research_roster_corrections as review


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        self.book = audit.RepairBook(audit.change)
        self.report('v1', audit.ROSTER, audit.roster_value(['A','B']))
        self.statement = review.source_field('light')
        self.report('original', self.statement, 'first')
        self.source = review.source_at(self.book, 'stage', 'light', audit.DAY, through_hash=self.pin)

    @property
    def pin(self):
        return self.book.ledger.ledger_head_hash

    def report(self, event, field, value):
        self.book.submit(event, 'stage', field, audit.DAY, effective=audit.DAY, value=value,
                         action='report', source='user_statement')

    def read(self, pin):
        return review.correction_at(self.book, 'stage', 'light', audit.DAY, through_hash=pin)

    def fix(self, event='fix', **kwargs):
        return review.correct(self.book, self.source, event, audit.DAY, through_hash=self.pin, **kwargs)

    def test_version_change_and_stale_display(self):
        first = self.fix(position=1)
        self.report('v2', audit.ROSTER, audit.roster_value(['B','A']))
        self.assertEqual(self.read(self.pin).status, 'revision_mismatch')
        with self.assertRaises(ValueError):
            self.fix('late', position=2)
        with self.assertRaises(ValueError):
            review.withdraw(self.book, self.source, 'old', audit.DAY, through_hash=first, target='fix')
        self.assertEqual(self.read(first).person, 'A')
        self.assertEqual(self.read(self.fix('named', person='B')).person, 'B')

    def test_duplicate_and_replaced_correction(self):
        original = self.fix(person='A')
        self.assertEqual(self.fix(person='A'), original)
        with self.assertRaises(ValueError):
            self.fix(person='B')
        new = self.fix('new', person='B')
        with self.assertRaises(ValueError):
            review.withdraw(self.book, self.source, 'drop', audit.DAY, through_hash=new, target='fix')
        review.withdraw(self.book, self.source, 'drop', audit.DAY, through_hash=new, target='new')
        self.assertEqual(self.read(self.pin).status, 'no_assignment')
        self.assertEqual(self.read(original).person, 'A')

    def test_identical_source_and_invalid_reference(self):
        first = self.pin
        for args in ({}, {'person':'A','position':1}, {'position':True}, {'position':3}):
            with self.assertRaises(ValueError):
                self.fix(**args)
        self.assertEqual(self.pin, first)
        self.fix(position=2)
        self.report('new', self.statement, 'first')
        self.assertEqual(self.read(self.pin).status, 'no_assignment')
        with self.assertRaises(ValueError):
            self.fix('stale', person='B')
        with self.assertRaises(ValueError):
            self.read('')

    def test_independent_histories(self):
        for kind in ('pos0','pos1','name0','name1'):
            row = dict(task='light', names=['A','B'], record='notice', gold=kind)
            events = audit.build(row).ledger.ledger_events
            self.assertEqual(audit.verify(row, events)['person'], row['names'][int(kind[-1])])
