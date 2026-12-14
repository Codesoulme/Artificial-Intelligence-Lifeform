from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from scripts import spora_reviewed_roles as roles


class ReviewedRoleTests(unittest.TestCase):
    def setUp(self):
        self.book = SimpleNamespace(index={}, notes={})
        self.entries = {}
        self.state = SimpleNamespace(book=self.book, records={}, active=lambda: self.entries)
        self.frame = '甲帮乙登记'
        self.base = torch.zeros(5, 3)
        self.anchors = torch.eye(5)[:3]
        self.x = torch.eye(5)[3]
        self.model = roles.ReviewedRoles(None, self.base, self.anchors, {self.frame: self.x})
        self.model._current = lambda pins: roles.support(self.state)

    def add(self, ref, person, scope='correction', names=('郑林', '张宁')):
        turn = 'turn-'+ref
        self.book.index[ref] = SimpleNamespace(generation=turn)
        self.book.notes[ref] = dict(text=roles.decision(person))
        text = f'{names[0]}帮{names[1]}登记：已经搬了家。'
        self.state.records[turn] = dict(provenance_route=roles.ROUTE, user_input=roles.question(text, names),
                                        answer=roles.decision(None))
        self.entries['pin-'+ref] = dict(scope=scope, observation=ref)

    def test_conflict_does_not_choose_and_duplicate_changes_lineage_not_weights(self):
        self.add('a', '张宁')
        original = self.model.prepare(None)
        first = self.model.read(None, original, [self.x])
        self.assertEqual(first['predictions'][0]['local'], 1)
        self.add('b', '叶青', names=('刘飞', '叶青'))
        duplicate = self.model.prepare(None)
        second = self.model.read(None, duplicate, [self.x])
        self.assertNotEqual(original, duplicate)
        self.assertEqual(first['weights'], second['weights'])
        self.assertEqual(second['dependencies'], ['pin-a', 'pin-b'])
        self.add('c', '郑林')
        self.assertFalse(roles.support(self.state))
        with self.assertRaisesRegex(ValueError, 'Stale'):
            self.model.read(None, duplicate, [self.x])
        self.entries.pop('pin-c')
        self.entries.pop('pin-a')
        now = self.model.prepare(None)
        self.assertEqual(self.model.read(None, now, [self.x])['dependencies'], ['pin-b'])

    def test_other_scopes_and_routes_are_not_labels(self):
        self.add('a', '郑林', scope='preference')
        self.add('b', '张宁', scope='outcome')
        self.add('c', '郑林')
        self.state.records['turn-c']['provenance_route'] = 'off'
        self.assertFalse(roles.support(self.state))

    def test_foreign_person_and_implicit_text_are_not_labels(self):
        self.add('a', '李林')
        for text in (roles.decision('李林'), '很好', '张宁'):
            self.book.notes['a']['text'] = text
            with self.assertRaisesRegex(ValueError, 'explicit owner'):
                self.model.prepare(None)
        self.book.notes['a']['text'] = roles.decision(None)
        self.assertEqual(roles.support(self.state)[self.frame][0], 2)

    def test_reversed_roster_is_rejected(self):
        self.add('a', '张宁')
        self.state.records['turn-a']['user_input'] = roles.question('郑林帮张宁登记：已经搬了家。', ['张宁', '郑林'])
        with self.assertRaisesRegex(ValueError, 'order'):
            self.model.prepare(None)

    def test_fit_invalidated_before_return_does_not_install(self):
        self.add('a', '张宁')
        self.model._current = Mock(side_effect=[roles.support(self.state), {}])
        with self.assertRaisesRegex(ValueError, 'during fitting'):
            self.model.prepare(None)
        self.assertIsNone(self.model._reader)

    def test_mid_batch_withdrawal_discards_entire_result(self):
        self.add('a', '张宁')
        handle = self.model.prepare(None)

        def batch():
            yield self.x
            self.entries.clear()
            yield self.x

        with self.assertRaisesRegex(ValueError, 'during read'):
            self.model.read(None, handle, batch())
        with self.assertRaisesRegex(ValueError, 'Stale'):
            self.model.read(None, handle, [self.x])
        clean = self.model.prepare(None)
        self.assertEqual(self.model.read(None, clean, [self.x])['predictions'][0]['local'], 0)

    def test_changed_weights_even_without_changed_argmax_are_rejected(self):
        self.add('a', '张宁')
        handle = self.model.prepare(None)
        self.base.fill_(1)
        self.assertEqual(self.model.read(None, handle, [self.x])['predictions'][0]['local'], 1)
        self.model._reader.bank.values.mul_(1.01)
        with self.assertRaisesRegex(ValueError, 'during read'):
            self.model.read(None, handle, [self.x])
