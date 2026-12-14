from copy import deepcopy
from dataclasses import replace
import unittest

import torch

from spora.research_bitemporal_repair import RepairBook
from spora.research_daily_counts import count_field
from spora.research_grounded_roles import GroundedRoles, RoleGrant, support_at


DAYS = ('2026-01-01', '2026-01-02')
FIELD = count_field('piece')


def submit(book, key, action, **details):
    source = {'report': 'user_statement', 'review': 'user_confirmation'}.get(action, 'user_undo')
    book.submit(key, 'a', FIELD, DAYS[1], action=action, source=source, **details)
    return book.ledger.ledger_head_hash


def example(values=('0', '6'), signal='change'):
    book = RepairBook(lambda *_: 'change')
    for i, value in enumerate(values):
        submit(book, str(i), 'report', effective=DAYS[i], value=value)
    pin = submit(book, 'review', 'review', target='1', basis='0', signal=signal)
    grant = RoleGrant(pin, 'a', FIELD, DAYS, ('0', '1'), values, 'q', 1, 'synthetic_role_confirmation')
    return book, grant


class GroundedRoleTests(unittest.TestCase):
    def setUp(self):
        self.book, self.grant = example()
        self.x = torch.eye(4)
        self.reader = GroundedRoles(torch.zeros(4, 3), self.x[:2], {'q': self.x[2]}, [self.grant])

    def current(self, **kwargs):
        return self.reader.read_batch(self.book, self.x[2:3], **kwargs)['predictions'][0]['local']

    def test_current_rebuild_and_historical_reads_do_not_replace_each_other(self):
        self.assertEqual(self.current(), 1)
        self.book.submit('noise', 'a', count_field('box'), DAYS[1], action='report',
                         source='user_statement', effective=DAYS[1], value='6')
        self.assertEqual(self.current(), 1)
        self.assertEqual(self.reader.builds, 1)
        submit(self.book, 'different', 'report', effective=DAYS[1], value='2')
        self.assertEqual(self.current(), 0)
        submit(self.book, 'same', 'report', effective=DAYS[1], value='6')
        self.assertEqual(self.current(through_hash=self.grant.review_hash), 1)
        self.assertEqual(self.current(), 0)
        self.assertEqual(self.reader.builds, 2)

    def test_revoke_and_new_review_require_new_grant(self):
        submit(self.book, 'undo', 'revoke', target='review')
        self.assertEqual(self.current(), 0)
        pin = submit(self.book, 'again', 'review', target='1', basis='0', signal='change')
        self.assertEqual(self.current(), 0)
        new = replace(self.grant, review_hash=pin)
        self.assertEqual(support_at(self.book, [self.grant, new], through_hash=pin), {'q': (1, (pin,))})

    def test_cutoff_foreign_branch_and_no_authorization(self):
        early = self.book.ledger.ledger_events[1]['event_hash']
        self.assertEqual(self.current(through_hash=early), 0)
        self.assertFalse(support_at(self.book, [], through_hash=self.grant.review_hash))
        fork, _ = example(('3', '6'))
        self.assertFalse(support_at(fork, [self.grant], through_hash=fork.ledger.ledger_head_hash))
        with self.assertRaisesRegex(ValueError, 'receipt'):
            self.current(through_hash='wrong')

    def test_withdrawal_of_either_dependency_and_equal_replacement(self):
        for i in range(2):
            book, grant = example()
            submit(book, 'undo', 'withdraw', target=str(i))
            pin = submit(book, 'again', 'report', effective=DAYS[i], value=grant.values[i])
            self.assertFalse(support_at(book, [grant], through_hash=pin))

    def test_independent_equal_measurements_but_not_ambiguous_alias(self):
        book, grant = example(('0', '0'), signal='alias')
        self.assertIn('q', support_at(book, [grant], through_hash=grant.review_hash))
        book, grant = example(signal='alias')
        with self.assertRaisesRegex(ValueError, 'observations'):
            support_at(book, [grant], through_hash=grant.review_hash)

    def test_mismatched_payloads_and_forged_history(self):
        grant = self.grant
        for change in (dict(label=True), dict(source='model_inference'), dict(entity='b'),
                       dict(field='other'), dict(reports=('1', '0')), dict(values=('1', '6'))):
            with self.assertRaises(ValueError):
                support_at(self.book, [replace(grant, **change)], through_hash=grant.review_hash)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            support_at(self.book, [grant, grant], through_hash=grant.review_hash)
        events = deepcopy(self.book.ledger.ledger_events)
        events[0]['payload']['request']['value'] = '4'
        with self.assertRaisesRegex(ValueError, 'hash'):
            RepairBook.replay(events, lambda *_: 'change')

    def test_revision_during_batch_aborts_without_committing_the_reader(self):
        def queries():
            yield self.x[2]
            submit(self.book, 'undo', 'withdraw', target='1')

        with self.assertRaisesRegex(ValueError, 'changed during'):
            self.reader.read_batch(self.book, queries())
        self.assertEqual(self.reader.builds, 0)
        self.assertEqual(self.current(), 0)
