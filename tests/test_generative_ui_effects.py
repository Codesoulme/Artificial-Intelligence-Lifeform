import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import audit_spora_ui_effects as demo
from scripts import audit_spora_ui_goal_effects as goals
from spora.research_ui_effects import EffectIndex, LedgerEffects, learn_effects


class EffectTests(unittest.TestCase):
    def setUp(self):
        self.key = demo.Ed25519PrivateKey.generate()
        self.catalog = 'sort-v1'
        self.options = dict(catalog=self.catalog, signer=demo.SIGNER, public_key=self.key.public_key())

    def record(self, n, effect, *, applied=True, button=0, store=None):
        host = demo.host
        session = host.GenerativeUISession(store or host.LearnedRevisionState(host.RevisionState(), None, None, None))
        buttons = demo.CATALOGS[self.catalog][0]
        session.begin('测试', host.reference(buttons, buttons[button]), ui_instance_id=str(n))
        session.render('terminal')
        action = session.apply_action('control', 'change', ui_instance_id=str(n), requires_outcome=True)
        session.record_outcome(action['event_id'], applied=applied, state_code=effect)
        return session, demo.sign(session, self.catalog, self.key)

    def test_tampering_and_wrong_catalog(self):
        session, signature = self.record(1, 'descending')
        verified = learn_effects([(session, signature)], **self.options)
        self.assertEqual(verified.suggest(self.catalog, 'descending'), 'option-0')
        with self.assertRaisesRegex(ValueError, 'catalog mismatch'):
            verified.suggest('filter-v1', 'descending')
        for replacement in (dict(catalog='filter-v1'), dict(signer='other'),
                            dict(public_key=demo.Ed25519PrivateKey.generate().public_key())):
            with self.assertRaisesRegex(ValueError, 'receipt mismatch'):
                learn_effects([(session, signature)], **{**self.options, **replacement})
        session.current.outcome['state_code'] = 'ascending'
        with self.assertRaisesRegex(ValueError, 'receipt mismatch'):
            learn_effects([(session, signature)], **self.options)

    def test_conflict_failure_duplicates_and_revocation(self):
        a = self.record(1, 'ascending')
        b = self.record(2, 'descending')
        failed = self.record(3, 'descending', applied=False)
        expected = EffectIndex(self.catalog, (('option-0', 'ascending'),))
        self.assertEqual(learn_effects([a, failed, a], **self.options), expected)
        self.assertEqual(learn_effects([a, b], **self.options).entries, ())
        self.assertEqual(learn_effects([b, a], revoked=[b[0].current.pending_action_event_id],
                                       **self.options), expected)
        c = self.record(4, 'ascending', button=1)
        effects = learn_effects([a, c], **self.options)
        self.assertIsNone(effects.suggest(self.catalog, 'ascending'))
        self.assertIsNone(effects.suggest(self.catalog, 'descending'))

    def test_withdrawal_survives_archive_and_refreshes_old_reader(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'ledger.json'
            writer = demo.open_state(path, demo.DIGEST)
            a = self.record(1, 'ascending', store=writer)
            reader = demo.open_state(path, demo.DIGEST)
            old = demo.host.GenerativeUISession.restore(reader, '1')
            live = LedgerEffects([(old, a[1])], **self.options)
            self.assertEqual(live.suggest(self.catalog, 'ascending'), 'option-0')
            action = old.current.pending_action_event_id
            index = LedgerEffects([a], **self.options)
            with self.assertRaisesRegex(ValueError, 'Unauthorized'):
                index.withdraw(action, demo.Ed25519PrivateKey.generate())
            with self.assertRaisesRegex(ValueError, 'Unauthorized'):
                index.withdraw('unknown', self.key)
            event = index.withdraw(action, self.key)
            self.assertIsNone(live.suggest(self.catalog, 'ascending'))
            b = self.record(2, 'descending', store=writer)
            with writer._write_lock():
                writer.state.compact_ledger(Path(folder), max_active_events=3, keep_events=1)
                writer._save()
            count = writer.state.ledger_event_count
            self.assertEqual(index.withdraw(action, self.key), event)
            self.assertEqual(writer.state.ledger_event_count, count)
            late = (old, demo.sign(old, self.catalog, self.key))
            self.assertEqual(learn_effects([late], **self.options).entries, ())
            self.assertEqual(learn_effects([a, b], **self.options).entries, (('option-0', 'descending'),))
            self.assertIsNone(live.suggest(self.catalog, 'ascending'))
            with self.assertRaisesRegex(ValueError, 'single persisted'):
                learn_effects([late, b], **self.options)

    def test_ledger_hash_alone_cannot_authorize_withdrawal(self):
        with TemporaryDirectory() as folder:
            store = demo.open_state(Path(folder) / 'ledger.json', demo.DIGEST)
            a = self.record(1, 'ascending', store=store)
            live = LedgerEffects([a], **self.options)
            live.withdraw(a[0].current.pending_action_event_id, self.key)
            with store._write_lock():
                body = store.state.ledger_events[-1]['payload']
                store.state.append_ledger_event('ui.effect_withdrawn', {**body, 'receipt': a[1]},
                                                source='verified_tool', idempotency_key='forged')
                store._save()
            with self.assertRaisesRegex(ValueError, 'authority'):
                live.suggest(self.catalog, 'ascending')

    def test_ambiguous_observation(self):
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            demo.classify('sort-v1', [1, 1], [1, 1])
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            demo.classify('filter-v1', [-1, 0], [])

    def test_no_dispatch_without_evidence_or_decision(self):
        empty = {name: {'effects': EffectIndex(name, ())} for name in goals.TASKS}
        rows = goals.evaluate(empty, lambda q, left, right: 1 if left < right else -1)
        self.assertTrue(all(r['goal'] and not r['observed'] for r in rows))
        for name, tasks in goals.TASKS.items():
            empty[name]['effects'] = EffectIndex(name, (('option-0', tasks[0][0]), ('option-1', tasks[1][0])))
        rows = goals.evaluate(empty, lambda *args: 0)
        self.assertTrue(all(r['goal'] is None and r['observed'] is None for r in rows))
