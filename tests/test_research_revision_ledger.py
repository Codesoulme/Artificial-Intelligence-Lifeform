import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from spora.research_explicit_facts import ExplicitFact
from spora.research_learned_revision_state import LearnedRevisionState
from spora.research_revision_spans import RevisionSpan
from spora.research_revision_state import RevisionState


def role_spans():
    return [
        RevisionSpan('person', 0, 2),
        RevisionSpan('trigger', 2, 4),
        RevisionSpan('task', 4, 6),
    ]


class RevisionLedgerTests(unittest.TestCase):
    def test_memory_and_candidate_events_form_verified_hash_chain(self):
        state = RevisionState(session_id='ledger-test')
        state.observe('赵晴负责签到。')
        state.queue_proposals('苏瑶负责签到。', role_spans(), source_kind='web')
        self.assertTrue(state.confirm_pending(1))
        summary = state.verify_event_ledger()
        self.assertGreaterEqual(summary['events'], 4)
        self.assertEqual(summary['head_hash'], state.ledger_head_hash)
        self.assertEqual(
            [event['parent_event_id'] for event in state.ledger_events[1:]],
            [event['event_id'] for event in state.ledger_events[:-1]],
        )
        self.assertIn(
            'candidate.accepted',
            [event['kind'] for event in state.ledger_events],
        )
        exported = state.answer('事件账本 JSON')
        self.assertIn(state.ledger_head_hash, exported)

    def test_idempotency_key_prevents_duplicate_ledger_event(self):
        state = RevisionState()
        first = state.append_ledger_event(
            'observation',
            {'value': 1},
            source='user_statement',
            idempotency_key='same-observation',
        )
        duplicate = state.append_ledger_event(
            'observation',
            {'value': 2},
            source='user_statement',
            idempotency_key='same-observation',
        )
        self.assertFalse(first['duplicate'])
        self.assertTrue(duplicate['duplicate'])
        self.assertEqual(len(state.ledger_events), 1)
        self.assertEqual(state.verify_event_ledger()['events'], 1)

    def test_time_and_constraint_changes_enter_same_ledger(self):
        state = RevisionState()
        state.observe('会议改到明天下午三点，回答不超过八十个字。')
        kinds = [event['kind'] for event in state.ledger_events]
        self.assertIn('time.changed', kinds)
        self.assertIn('constraint.changed', kinds)
        self.assertEqual(state.verify_event_ledger()['head_hash'], state.ledger_head_hash)

    def test_external_bundle_commits_candidate_and_fact_once_and_restores(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'state.json'
            learned = LearnedRevisionState(
                RevisionState(),
                None,
                None,
                None,
                state_path=path,
                head_sha256='a' * 64,
                session_id='bundle-session',
            )
            learned.extract_spans = lambda text: role_spans()
            bundle = learned.observe_external_bundle(
                '苏瑶负责签到。会议要求正式着装。',
                source_kind='document',
                source_ref='notice.md',
                facts=(ExplicitFact('formal', True, '会议要求正式着装。'),),
            )
            self.assertEqual(len(bundle['proposals']), 1)
            self.assertEqual(bundle['facts']['observed'], ['formal'])
            self.assertEqual(learned.revision, 1)
            self.assertEqual(learned.state.verify_event_ledger()['events'], 2)

            restored = LearnedRevisionState(
                RevisionState(),
                None,
                None,
                None,
                state_path=path,
                head_sha256='a' * 64,
                session_id='restart-session',
            )
            self.assertIs(restored.state.facts['formal'], True)
            self.assertEqual(len(restored.state.pending), 1)
            self.assertEqual(
                restored.state.ledger_head_hash,
                learned.state.ledger_head_hash,
            )
            self.assertEqual(restored.state.verify_event_ledger()['events'], 2)

    def test_tampered_persisted_ledger_is_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'state.json'
            learned = LearnedRevisionState(
                RevisionState(),
                None,
                None,
                None,
                state_path=path,
                head_sha256='a' * 64,
            )
            learned.observe_facts(
                (ExplicitFact('formal', True, '会议要求正式着装。'),),
                source_kind='document',
            )
            payload = json.loads(path.read_text(encoding='utf-8'))
            payload['state']['ledger_events'][0]['payload']['value'] = False
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
            with self.assertRaises(ValueError):
                LearnedRevisionState(
                    RevisionState(),
                    None,
                    None,
                    None,
                    state_path=path,
                    head_sha256='a' * 64,
                )

    def test_legacy_state_without_ledger_is_rebuilt_on_load(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'state.json'
            learned = LearnedRevisionState(
                RevisionState(),
                None,
                None,
                None,
                state_path=path,
                head_sha256='a' * 64,
            )
            learned.observe_facts(
                (ExplicitFact('formal', True, '会议要求正式着装。'),),
                source_kind='document',
            )
            payload = json.loads(path.read_text(encoding='utf-8'))
            payload['state'].pop('ledger_events')
            payload['state'].pop('ledger_head_hash')
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')

            restored = LearnedRevisionState(
                RevisionState(),
                None,
                None,
                None,
                state_path=path,
                head_sha256='a' * 64,
            )
            self.assertEqual(restored.state.verify_event_ledger()['events'], 1)
            self.assertTrue(
                restored.state.ledger_events[0]['payload']['legacy_migrated']
            )


if __name__ == '__main__':
    unittest.main()
