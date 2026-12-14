import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from scripts.spora_rating_choice_commands import RatingChoiceCommands
from scripts.spora_version_chat import VersionChat
from spora.research_numeric_preference import RequirementStrength
from spora.research_rating_choice_store import RatingChoiceStore


class RatingChoiceTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.path = Path(folder) / 'ratings.sqlite3'
        self.store = self.enterContext(RatingChoiceStore(self.path, 'test binding'))
        self.chat = RatingChoiceCommands(self.store)
        self.chat.dispatch('/评分 甲店 | 4.2')
        self.chat.dispatch('/评分 乙店 | 4.3')
        self.chat.dispatch('/评分要求 必须 | 4.5')

    def test_ambiguous_focus_proposes_nothing_and_unrelated_updates_keep_scope(self):
        self.assertEqual(self.chat.dispatch('这家评分低一点也行。')['kind'], 'rating_clarify')
        self.chat.dispatch('/评估候选 甲店')
        self.assertEqual(self.chat.dispatch('这家评分低一点也行。')['candidate'], '甲店')
        with self.assertRaises(ValueError):
            self.chat.dispatch('/确认例外 乙店')
        self.chat.dispatch('/评分 乙店 | 4.1')
        self.chat.dispatch('/确认例外 甲店')
        self.assertTrue(self.store.read().has_exception('甲店'))
        self.assertFalse(self.store.read().has_exception('乙店'))

    def test_old_proposal_cannot_restore_an_exception_consumed_by_another_session(self):
        other = self.enterContext(RatingChoiceStore(self.path, 'test binding'))
        second = RatingChoiceCommands(other)
        self.chat.dispatch('/例外 甲店')
        second.dispatch('/例外 甲店')
        self.chat.dispatch('/确认例外 甲店')
        first = self.chat.dispatch('/选择候选 甲店')
        self.assertTrue(first['used_exception'])
        with self.assertRaises(ValueError):
            second.dispatch('/确认例外 甲店')
        retry = second.dispatch('/选择候选 甲店')
        self.assertTrue(retry['repeated'])
        self.assertEqual(first['tick'], retry['tick'])
        self.assertFalse(other.read().has_exception('甲店'))

    def test_failed_database_write_keeps_both_choice_and_exception(self):
        self.chat.dispatch('/例外 甲店')
        self.chat.dispatch('/确认例外 甲店')
        self.store.connection.execute("""CREATE TRIGGER simulate_failure BEFORE UPDATE ON rating_state
            BEGIN SELECT RAISE(ABORT, 'simulated write failure'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            self.chat.dispatch('/选择候选 甲店')
        state = self.store.read()
        self.assertIsNone(state.selection)
        self.assertTrue(state.has_exception('甲店'))
        self.store.connection.execute('DROP TRIGGER simulate_failure')
        self.assertTrue(self.chat.dispatch('/选择候选 甲店')['used_exception'])

    def test_restart_discards_proposal_and_a_fresh_rule_rejects_an_old_confirmation(self):
        self.chat.dispatch('/例外 甲店')
        with RatingChoiceStore(self.path, 'test binding') as reopened:
            resumed = RatingChoiceCommands(reopened)
            with self.assertRaises(ValueError):
                resumed.dispatch('/确认例外 甲店')
            reopened.update(lambda state: state.set_requirement(4500, RequirementStrength.PREFERRED))
        with self.assertRaises(ValueError):
            self.chat.dispatch('/确认例外 甲店')
        self.assertFalse(self.store.read().has_exception('甲店'))

    def test_snapshot_binding_and_legacy_directives(self):
        with self.assertRaises(ValueError):
            RatingChoiceStore(self.path, 'different binding')
        self.assertIsNone(self.chat.dispatch('/记 沈予安 | 饮品 | 茶'))
        self.assertIsNone(self.chat.dispatch('以后所有候选评分都可以低一点。'))
        self.assertEqual(self.store.read().describe('甲店')['strength'], 'MANDATORY')


    def test_rating_turn_clears_other_dialogue_scope_but_preserves_its_proposal(self):
        model = SimpleNamespace(get_input_embeddings=lambda: torch.nn.Embedding(2, 8))
        session = VersionChat(None, model, None, None, None, {}, ordinary_tokens=8, rating_choices=self.chat)
        session.scope, session.pending = ('old scope',), object()
        session.dispatch('/评估候选 甲店')
        self.assertEqual(session.scope, ())
        self.assertIsNone(session.pending)
        self.assertEqual(session.dispatch('这家评分低一点也行。')['kind'], 'rating_proposal')
        self.assertEqual(self.chat.pending.name, '甲店')


    def test_an_approved_unused_exception_survives_a_store_reopen(self):
        self.chat.dispatch('/例外 甲店')
        self.chat.dispatch('/确认例外 甲店')
        with RatingChoiceStore(self.path, 'test binding') as reopened:
            resumed = RatingChoiceCommands(reopened)
            self.assertTrue(resumed.dispatch('/评估候选 甲店')['exception'])
            self.assertTrue(resumed.dispatch('/选择候选 甲店')['used_exception'])
        self.assertFalse(self.store.read().has_exception('甲店'))

    def test_failed_new_candidate_review_does_not_leave_prior_focus(self):
        self.chat.dispatch('/评估候选 甲店')
        self.chat.dispatch('这家评分低一点也行。')
        with self.assertRaises(ValueError):
            self.chat.dispatch('/评估候选 未登记店')
        self.assertEqual(self.chat.dispatch('这家评分低一点也行。')['kind'], 'rating_clarify')
        with self.assertRaises(ValueError):
            self.chat.dispatch('/确认例外 甲店')


if __name__ == '__main__':
    unittest.main()
