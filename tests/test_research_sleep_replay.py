from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from spora.research_explicit_facts import ExplicitFact
from spora.research_learned_revision_state import LearnedRevisionState
from spora.research_revision_spans import RevisionSpan
from spora.research_revision_persistence import (
    load_revision_state,
    save_revision_state,
)
from spora.research_revision_state import RevisionState
from spora.research_sleep_replay import (
    build_sleep_candidates,
    plan_sleep_replay,
    validate_sleep_candidates,
)


def role_spans():
    return [
        RevisionSpan('person', 0, 2),
        RevisionSpan('trigger', 2, 4),
        RevisionSpan('task', 4, 6),
    ]


class SleepReplayTests(unittest.TestCase):
    def test_confirmed_fact_and_relation_become_promotable_candidates(self):
        state = RevisionState(session_id='sleep-v1')
        state.observe_spans('赵晴负责签到。', role_spans())
        state.update_fact(
            'formal',
            True,
            source_kind='document',
            text='会议要求正式着装。',
            source_ref='notice.md',
        )
        plan = plan_sleep_replay(state, budget=32)
        self.assertEqual(plan['summary']['selected_events'], 2)
        self.assertEqual(plan['summary']['candidates'], 2)
        self.assertEqual(plan['summary']['promotable'], 2)
        self.assertEqual(
            {candidate['kind'] for candidate in plan['candidates']},
            {'fact', 'relation'},
        )
        self.assertTrue(all(
            candidate['evidence_ids']
            for candidate in plan['candidates']
        ))

    def test_equal_priority_fact_conflict_is_not_promotable(self):
        state = RevisionState()
        state.update_fact(
            'formal',
            True,
            source_kind='tool_receipt',
            text='回执一。',
        )
        state.update_fact(
            'formal',
            False,
            source_kind='tool_receipt',
            text='回执二。',
        )
        plan = plan_sleep_replay(state, budget=8)
        candidate = next(
            item for item in plan['candidates']
            if item['kind'] == 'fact'
        )
        self.assertEqual(candidate['status'], 'conflict')
        self.assertFalse(candidate['promotable'])
        self.assertIn('unresolved_conflict', candidate['validation']['reasons'])

    def test_missing_evidence_is_rejected_by_validator(self):
        state = RevisionState()
        state.update_fact(
            'formal',
            True,
            source_kind='document',
            text='会议要求正式着装。',
        )
        candidates = build_sleep_candidates(
            state,
            [
                event for event in state.ledger_events
                if event['kind'] == 'fact.recorded'
            ],
        )
        candidates[0]['evidence_ids'] = ['missing-event']
        validated = validate_sleep_candidates(state, candidates)
        self.assertFalse(validated[0]['promotable'])
        self.assertIn('missing_evidence', validated[0]['validation']['reasons'])

    def test_time_and_constraint_candidates_require_supporting_events(self):
        state = RevisionState()
        state.observe('会议改到明天下午三点，回答不超过八十个字。')
        plan = plan_sleep_replay(state, budget=16)
        kinds = {candidate['kind']: candidate for candidate in plan['candidates']}
        self.assertTrue(kinds['time']['promotable'])
        self.assertTrue(kinds['constraint']['promotable'])

    def test_sleep_replay_event_is_idempotent_and_persistent(self):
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
                source_ref='notice.md',
            )
            first = learned.run_sleep_replay(budget=8)
            self.assertTrue(first['sleep_event_id'])
            self.assertFalse(first['duplicate'])
            revision = learned.revision
            second = learned.run_sleep_replay(budget=8)
            self.assertTrue(second['duplicate'])
            self.assertEqual(second['sleep_event_id'], first['sleep_event_id'])
            self.assertEqual(learned.revision, revision)
            self.assertEqual(
                learned.state.ledger_events[-1]['kind'],
                'sleep.replay_completed',
            )

            restored = LearnedRevisionState(
                RevisionState(),
                None,
                None,
                None,
                state_path=path,
                head_sha256='a' * 64,
            )
            self.assertEqual(
                restored.state.ledger_events[-1]['event_id'],
                first['sleep_event_id'],
            )
            self.assertEqual(
                restored.state.verify_event_ledger()['head_hash'],
                restored.state.ledger_head_hash,
            )

    def test_sleep_replay_reads_fact_from_archived_segment(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'state.json'
            state = RevisionState()
            state.facts['formal'] = True
            state.append_ledger_event(
                'fact.recorded',
                {
                    'fact': 'formal',
                    'value': True,
                    'source_kind': 'document',
                    'recorded_at_utc': '2026-12-12T00:00:00+00:00',
                },
                source='document',
                idempotency_key='fact-formal',
            )
            state.append_ledger_event(
                'observation',
                {'note': 'keep active'},
                source='user_statement',
                idempotency_key='active-observation',
            )
            state.append_ledger_event(
                'observation',
                {'note': 'trigger compaction'},
                source='user_statement',
                idempotency_key='compaction-observation',
            )
            save_revision_state(
                path,
                state,
                'a' * 64,
                0,
                ledger_segment_threshold=2,
                ledger_keep_events=1,
            )
            restored, _ = load_revision_state(path, 'a' * 64)
            self.assertEqual(len(restored.ledger_segments), 1)
            self.assertTrue(all(
                event['kind'] == 'observation'
                for event in restored.ledger_events
            ))
            plan = plan_sleep_replay(restored, budget=8)
            self.assertEqual(plan['summary']['selected_events'], 1)
            self.assertEqual(plan['candidates'][0]['kind'], 'fact')
            self.assertTrue(plan['candidates'][0]['promotable'])


if __name__ == '__main__':
    unittest.main()
