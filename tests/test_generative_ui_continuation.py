from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from scripts import audit_spora_ui_transition_learning as learning
from spora.research_ui_effects import EffectIndex, LedgerEffects


audit = learning.audit
demo = audit.demo
ui = audit.ui
Continuation = audit.continuation.VerifiedContinuation


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'ledger.json'
        self.key = demo.Ed25519PrivateKey.generate()
        self.options = dict(catalog='sort-v1', public_key=self.key.public_key(), signer=demo.SIGNER)
        effects = EffectIndex('sort-v1', (('option-1', 'ascending'), ('option-0', 'descending')))
        self.effects = {'sort-v1': dict(effects=effects)}
        self.store = demo.open_state(self.path, demo.DIGEST)
        self.session = audit.host.GenerativeUISession(self.store)
        self.session.begin('选择', ui.build('AB', self.effects), ui_instance_id='initial')
        self.session.render('terminal')
        audit.click(self.session, 'A', audit.VALUES)
        self.signature = demo.sign(self.session, 'sort-v1', self.key)

    def resume(self, **options):
        reader = demo.open_state(self.path, demo.DIGEST)
        return Continuation.restore(reader, 'initial', self.signature, **{**self.options, **options})

    def test_revocation_between_score_and_commit(self):
        turn = self.resume()
        live = LedgerEffects([(self.session, self.signature)], **self.options)
        live.withdraw(turn.action, self.key)
        with self.assertRaisesRegex(ValueError, 'Stale UI evidence'):
            turn.revise('换一个', ui.build('B', self.effects), ui_instance_id='next')
        with self.assertRaisesRegex(ValueError, 'Unavailable'):
            self.resume()
        self.assertEqual(self.store.state.ledger_event_count, 5)
        self.assertEqual(turn.session.current.state_version, 0)

    def test_missing_store_does_not_authorize_recreation(self):
        turn = self.resume()
        self.path.unlink()
        with self.assertRaisesRegex(ValueError, 'Stale UI evidence'):
            turn.revise('继续', ui.build('A', self.effects), ui_instance_id='next')
        self.assertFalse(self.path.exists())

    def test_archive_and_single_use(self):
        with self.store._write_lock():
            self.store.state.compact_ledger(self.path.parent, max_active_events=3, keep_events=1)
            self.store._save()
        turn = self.resume()
        stale = self.resume()
        self.assertEqual((turn.effect, turn.intent), ('ascending', 'option-1'))
        self.assertIsNone(turn.session.current.question)
        spec = ui.build('B', self.effects)
        turn.revise('换一个', spec, ui_instance_id='next')
        with self.assertRaisesRegex(ValueError, 'Consumed'):
            turn.revise('重复', spec, ui_instance_id='again')
        with self.assertRaisesRegex(ValueError, 'Stale'):
            stale.revise('过期', spec, ui_instance_id='later')
        turn.session.render('terminal')
        audit.click(turn.session, 'B', audit.NEXT)
        with self.assertRaisesRegex(ValueError, 'receipt mismatch'):
            self.resume()
        self.signature = demo.sign(turn.session, 'sort-v1', self.key)
        self.assertEqual(self.resume().effect, 'descending')

    def test_reject_wrong_signer_or_scope(self):
        for options in (dict(catalog='filter-v1'), dict(signer='unknown'),
                        dict(public_key=demo.Ed25519PrivateKey.generate().public_key())):
            with self.assertRaisesRegex(ValueError, 'receipt mismatch'):
                self.resume(**options)


class HistoryLearningTests(unittest.TestCase):
    def test_whole_request_and_no_target_in_inputs(self):
        row = next(audit.cases())
        other = dict(row, group='absolute', previous='B', expected='B')
        self.assertEqual(learning.inputs(row), learning.inputs(other))
        for mode in audit.MODES:
            pairs = list(audit.prompts(row['codes'], 'ascending', row['question'], mode))
            self.assertEqual([q for _, q in pairs], [row['question']] * 2)
        with self.assertRaises(ValueError):
            list(audit.prompts(row['codes'], 'positive', row['question'], 'relative'))

    def test_partial_evidence_and_complete_rollback(self):
        rows = learning.groups()['practice'][:4]
        observed = [r['expected'] for r in rows]
        x = {learning.inputs(r): v for r, v in zip(rows[:2], torch.eye(2), strict=True)}
        self.assertFalse(learning.fit(rows, observed, x, [0, 1]))
        self.assertFalse(learning.fit(rows, observed, x, []))
        head = learning.fit(rows, observed, x, [0, 1, 2, 3])
        restored = learning.fit(rows, observed, x, [3, 2, 1, 0])
        for k in head:
            self.assertTrue(torch.equal(head[k], restored[k]))
        for r in rows:
            prev = audit.ui.CATALOG[r['previous']][2]
            self.assertEqual(learning.choose(r, x[learning.inputs(r)], head, prev), r['expected'])
        for bad in ([True], [0, 0], [-1], [4]):
            with self.assertRaises(ValueError):
                learning.fit(rows, observed, x, bad)
        with self.assertRaises(ValueError):
            learning.choose(rows[0], torch.ones(2), head, 'negative')

    def test_constant_answer_cannot_pass_reversal(self):
        rows = list(audit.cases())[:4]
        scores = torch.zeros(4, 2)
        self.assertEqual(audit.decisions(scores, rows), [None] * 4)
        summary = audit.summarize(rows, ['A'] * 4)['relative']
        self.assertEqual(summary, dict(n=4, exact=2, histories=0, opposite=0, all_four=0))
        with self.assertRaises(ValueError):
            audit.summarize(rows[:3], ['A'] * 3)
