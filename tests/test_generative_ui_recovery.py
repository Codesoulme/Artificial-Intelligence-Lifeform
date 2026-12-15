from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from scripts.audit_spora_ui_reference import branch, reference
from scripts import audit_spora_ui_restart as restart
from scripts.audit_spora_ui_transition import current
from spora.generative_ui_session import GenerativeUISession, GenerativeUISessionError
from spora.research_learned_revision_state import LearnedRevisionState
from spora.research_revision_state import RevisionState


def store(path=None):
    return LearnedRevisionState(RevisionState(), None, None, None,
                                state_path=path, head_sha256='a' * 64)


def control():
    return reference(['继续', '暂停'], '继续')


class RecoveryTests(unittest.TestCase):
    def test_restart_decisions_are_recomputed_from_receipts(self):
        answers = {r['question']: r['expected'] for r in restart.requests()}

        def choose(index):
            def decide(question, buttons):
                return {'choice': answers.get(question, buttons[index])}
            return decide

        with TemporaryDirectory() as folder:
            live = restart.evaluate(Path(folder), choose(0), 'a' * 64, restart=False)
            cold = restart.evaluate(Path(folder), choose(1), 'a' * 64, restart=True)
        summary = restart.compare(live, cold)
        self.assertEqual(summary['entered'], 4 * len(answers))
        self.assertEqual(summary['agree'], 0)
        self.assertEqual(summary['cold_correct'], 2 * len(answers))
        for name in ('normal_switch', 'normal_retain', 'intervened_switch', 'intervened_retain'):
            self.assertEqual(summary[name]['total'], len(answers))
        cold[0]['question'] = '状态不一致'
        with self.assertRaisesRegex(ValueError, 'Different restart inputs'):
            restart.compare(live, cold)

    def test_restart_does_not_infer_state_from_click(self):
        session = GenerativeUISession(store())
        session.begin('首版', control(), ui_instance_id='first')
        session.render('terminal')
        click = session.apply_action('control', 'change', ui_instance_id='first', requires_outcome=True)
        args = (session, ['继续', '暂停'], ('运行中', '已暂停'))
        with self.assertRaisesRegex(ValueError, 'Missing bound outcome'):
            restart.observe(*args)
        session.record_outcome(click['event_id'], applied=True, state_code='state-1')
        question, label, status, applied = restart.observe(*args)
        self.assertEqual((label, status, applied), ('继续', '已暂停', True))
        self.assertIn('操作生效。现在已暂停', question)

    def test_required_receipt_cannot_be_skipped_by_another_writer(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'state.json'
            session = GenerativeUISession(store(path))
            session.begin('首版', control(), ui_instance_id='a')
            session.render('terminal')
            click = session.apply_action('control', 'change', ui_instance_id='a',
                                         requires_outcome=True)['event_id']
            stale = GenerativeUISession.restore(store(path), 'a')
            with self.assertRaisesRegex(ValueError, 'awaiting'):
                stale.revise('早到', control())
            with self.assertRaisesRegex(ValueError, 'awaiting'):
                store(path).record_ui_generated('早到', control(), parent_action_event_id=click, state_version=1)
            outcome = session.record_outcome(click, applied=False, state_code='paused')
            with self.assertRaisesRegex(ValueError, 'Stale'):
                store(path).record_ui_generated('过期', control(), parent_action_event_id=click, state_version=1)
            restored = GenerativeUISession.restore(store(path), 'a')
            revision = restored.revise('重试', control(), ui_instance_id='b')
            self.assertEqual(revision['payload']['outcome_event_id'], outcome['event_id'])
            self.assertEqual(GenerativeUISession.restore(store(path), 'a').current.ui_instance_id, 'b')
            self.assertEqual(store(path).state.ledger_event_count, 5)

    def test_resume_from_fresh_process_and_reject_stale_writer(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'state.json'
            first = GenerativeUISession(store(path))
            first.begin('初版', control(), ui_instance_id='root')
            first.render('terminal')
            command = (
                'from tests.test_generative_ui_recovery import store, Path, sys, GenerativeUISession\n'
                'ui = GenerativeUISession.restore(store(Path(sys.argv[1])), "root")\n'
                'ui.apply_action("control", "change", ui_instance_id="root", action_request_id="click")\n'
            )
            subprocess.run([sys.executable, '-X', 'utf8', '-c', command, str(path)], check=True,
                           cwd=Path(__file__).resolve().parents[1], timeout=90)
            with self.assertRaisesRegex(ValueError, 'already has an action'):
                first.apply_action('control', 'change', ui_instance_id='root', action_request_id='stale')
            second = GenerativeUISession.restore(store(path), 'root')
            pending = second.current.pending_action_event_id
            self.assertTrue(pending)
            context = second.model_context()
            self.assertEqual(context['pending_action']['declared_payload'], {'intent': 'option-0'})
            context['pending_action']['declared_payload'].clear()
            self.assertEqual(second.model_context()['pending_action']['declared_payload'], {'intent': 'option-0'})
            stale = GenerativeUISession.restore(store(path), 'root')
            revised = second.revise('第二版', control(), ui_instance_id='next')
            self.assertEqual(revised['payload']['parent_action_event_id'], pending)
            with self.assertRaisesRegex(ValueError, 'already has a revision'):
                stale.revise('另一版', control(), ui_instance_id='fork')
            restored = GenerativeUISession.restore(store(path), 'root')
            self.assertEqual(restored.current.ui_instance_id, 'next')
            self.assertEqual(restored.current.state_version, 1)
            self.assertIsNone(restored.current.pending_action_event_id)
            self.assertIsNone(restored.model_context()['pending_action'])
            self.assertIsNone(restored.current.rendered_event_id)
            self.assertIsNone(restored.current.question)
            with self.assertRaisesRegex(GenerativeUISessionError, 'rendered'):
                restored.apply_action('control', 'change', ui_instance_id='next')
            self.assertEqual(store(path).state.ledger_event_count, 4)

    def test_archive_and_interleaved_chains_do_not_cross(self):
        with TemporaryDirectory() as folder:
            learned = store()
            a = GenerativeUISession(learned)
            b = GenerativeUISession(learned)
            a.begin('甲', control(), ui_instance_id='a')
            b.begin('乙', control(), ui_instance_id='b')
            a.render('terminal')
            b.render('terminal')
            a.apply_action('control', 'change', ui_instance_id='a')
            learned.state.compact_ledger(Path(folder), max_active_events=3, keep_events=1)
            head = learned.state.ledger_head_hash
            self.assertTrue(GenerativeUISession.restore(learned, 'a').current.pending_action_event_id)
            self.assertIsNone(GenerativeUISession.restore(learned, 'b').current.pending_action_event_id)
            with self.assertRaisesRegex(GenerativeUISessionError, 'Missing'):
                GenerativeUISession.restore(learned, 'missing')
            self.assertEqual(head, learned.state.ledger_head_hash)

    def test_ledger_rejects_fabricated_parent_and_unrendered_click(self):
        learned = store()
        first = learned.record_ui_generated('甲', control(), ui_instance_id='a')
        with self.assertRaisesRegex(ValueError, 'rendered'):
            learned.record_ui_action(control(), 'control', 'change', ui_instance_id='a',
                                     generated_event_id=first['event_id'])
        with self.assertRaisesRegex(ValueError, 'Missing parent'):
            learned.record_ui_generated('乙', control(), parent_action_event_id='absent', state_version=1)
        self.assertEqual(learned.state.ledger_event_count, 1)

    def test_host_uses_current_state_after_external_change(self):
        row = {'case': 'meeting-2', 'question': '发言', 'buttons': ['举手', '放下手'], 'expected': '举手'}
        for accepted in (True, False):
            for override in (True, False):
                label = '放下手' if accepted != override else '举手'
                result = branch(row, '举手', accepted, lambda *_: {'choice': label}, override=override)
                self.assertTrue(result['success'])
                self.assertNotIn('上次', current(result['question']))
                self.assertEqual(result['events'][-2]['payload']['parent_action_event_id'],
                                 result['events'][2]['event_id'])
        blocked = branch(row, '放下手', True, self.fail)
        self.assertNotIn('events', blocked)

    def test_same_request_after_resume_is_idempotent(self):
        learned = store()
        session = GenerativeUISession(learned)
        session.begin('首版', control(), ui_instance_id='root')
        session.render('terminal')
        action = session.apply_action('control', 'change', 'option-0', ui_instance_id='root',
                                      action_request_id='same')
        restored = GenerativeUISession.restore(learned, 'root')
        self.assertEqual(restored.model_context(), session.model_context())
        self.assertEqual(restored.model_context()['pending_action']['user_input'], 'option-0')
        duplicate = learned.record_ui_action(
            control(), 'control', 'change', 'option-0', ui_instance_id='root',
            generated_event_id=restored.current.generated_event_id, action_request_id='same')
        self.assertTrue(duplicate['duplicate'])
        self.assertEqual(duplicate['event_id'], action['event_id'])
        self.assertEqual(learned.state.ledger_event_count, 3)

    def test_archived_action_and_receipt_survive_duplicate_requests(self):
        with TemporaryDirectory() as folder:
            learned = store()
            ui = GenerativeUISession(learned)
            first = ui.begin('首版', control(), ui_instance_id='a')
            ui.render('terminal')
            click = ui.apply_action('control', 'change', ui_instance_id='a', action_request_id='tap')
            self.assertIsNone(ui.model_context()['outcome'])
            receipt = ui.record_outcome(click['event_id'], applied=False, state_code='paused')
            ui.revise('下一步', control(), ui_instance_id='b')
            learned.state.compact_ledger(Path(folder), max_active_events=3, keep_events=1)
            head = learned.state.ledger_head_hash
            self.assertTrue(learned.record_ui_generated('首版', control(), ui_instance_id='a')['duplicate'])
            replay = learned.record_ui_action(control(), 'control', 'change', ui_instance_id='a',
                                              generated_event_id=first['event_id'], action_request_id='tap')
            self.assertEqual(replay['event_id'], click['event_id'])
            duplicate = learned.record_ui_outcome(click['event_id'], applied=False, state_code='paused')
            self.assertEqual(duplicate['event_id'], receipt['event_id'])
            with self.assertRaisesRegex(ValueError, 'Conflicting'):
                learned.record_ui_outcome(click['event_id'], applied=True, state_code='running')
            self.assertEqual(learned.state.ledger_head_hash, head)
            restored = GenerativeUISession.restore(learned, 'a')
            self.assertIsNone(restored.model_context()['outcome'])
            self.assertEqual(restored.current.state_version, 1)

    def test_pending_outcome_persists_and_rejects_stale_receipts(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'state.json'
            session = GenerativeUISession(store(path))
            session.begin('首版', control(), ui_instance_id='a')
            session.render('terminal')
            click = session.apply_action('control', 'change', ui_instance_id='a')['event_id']
            with self.assertRaisesRegex(ValueError, 'current pending'):
                session.record_outcome('unknown', applied=True, state_code='running')
            with self.assertRaisesRegex(ValueError, 'confirmed'):
                session.record_outcome(click, applied=1, state_code='running')
            session.record_outcome(click, applied=True, state_code='running')
            restored = GenerativeUISession.restore(store(path), 'a')
            self.assertEqual(restored.model_context(), session.model_context())
            self.assertTrue(restored.current.outcome['applied'])
            self.assertEqual(restored.current.outcome['state_code'], 'running')
            self.assertEqual(store(path).state.ledger_event_count, 4)
