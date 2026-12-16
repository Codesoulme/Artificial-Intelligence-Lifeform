from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from scripts.audit_spora_ui_reference import reference
from spora.generative_ui_session import GenerativeUISession
from spora.research_ui_delivery import delivery_context, observe
from tests.test_generative_ui_recovery import control, store


def recover(path, target, action, root='first'):
    ui = GenerativeUISession.restore(store(path), root)
    before = delivery_context(ui, action)
    db = sqlite3.connect(target.as_uri() + '?mode=ro', uri=True)
    try:
        result = db.execute('SELECT status, state FROM results WHERE action=?', (action,)).fetchone()
    finally:
        db.close()
    if result:
        observe(ui, action, result[0], state_code=result[1])
    return before, delivery_context(ui, action)


def start(path=None, root='first'):
    ui = GenerativeUISession(store(path))
    ui.begin('继续', control(), ui_instance_id=root)
    ui.render('terminal')
    click = ui.apply_action('control', 'change', ui_instance_id=root,
                            action_request_id='tap', requires_outcome=True)
    return ui, click


def create_tables(db):
    db.execute('CREATE TABLE results (action TEXT PRIMARY KEY, status TEXT, state TEXT)')
    db.execute('CREATE TABLE submissions (action TEXT)')
    db.execute('CREATE TABLE effects (action TEXT)')


def submit(db, click, status):
    # A deliberately non-idempotent target makes a second submission observable.
    if click['duplicate']:
        return
    with db:
        db.execute('INSERT INTO submissions VALUES (?)', (click['event_id'],))
        if status == 'applied':
            db.execute('INSERT INTO effects VALUES (?)', (click['event_id'],))


class DeliveryTests(unittest.TestCase):
    def test_legacy_request_survives_archive_and_new_session(self):
        learned = store()
        old = GenerativeUISession(learned)
        old.begin('继续', control(), ui_instance_id='first')
        old.render('terminal')
        generation = old.current.generated_event_id
        _, template = start()
        legacy = learned.state.append_ledger_event(
            'ui.action', dict(template['payload'], generated_event_id=generation),
            source='user_statement', idempotency_key='ui-action:tap')

        def check_retry():
            head = learned.state.ledger_head_hash
            args = dict(ui_instance_id='first', generated_event_id=generation, action_request_id='tap')
            retry = learned.record_ui_action(control(), 'control', 'change', requires_outcome=True, **args)
            self.assertEqual(retry, dict(legacy, duplicate=True))
            with self.assertRaisesRegex(ValueError, 'another action'):
                learned.record_ui_action(control(), 'control', 'change', requires_outcome=False, **args)
            self.assertEqual(learned.state.ledger_head_hash, head)

        check_retry()
        other = GenerativeUISession(learned)
        other.begin('继续', control(), ui_instance_id='second')
        other.render('terminal')
        with TemporaryDirectory() as folder:
            learned.state.compact_ledger(Path(folder), max_active_events=3, keep_events=1)
            self.assertTrue(learned.state.ledger_segments)
            fresh = other.apply_action('control', 'change', ui_instance_id='second',
                                       action_request_id='tap', requires_outcome=True)
            self.assertFalse(fresh['duplicate'])
            self.assertNotEqual(fresh['event_id'], legacy['event_id'])
            check_retry()
            self.assertEqual(learned.state.ledger_event_count, 6)

    def test_same_request_in_independent_sessions(self):
        with TemporaryDirectory() as folder, ProcessPoolExecutor(
                max_workers=1, mp_context=get_context('spawn')) as pool:
            path, target = Path(folder)/'state.json', Path(folder)/'target.sqlite3'
            left, first = start(path)
            right, second = start(path, 'second')
            a, b = first['event_id'], second['event_id']
            self.assertNotEqual(a, b)
            self.assertEqual(left.current.pending_action, right.current.pending_action)
            self.assertEqual(first['payload']['action_request_id'], second['payload']['action_request_id'])
            head = store(path).state.ledger_head_hash
            for ui, foreign in ((left, b), (right, a)):
                for status, state in (('accepted', None), ('timeout', None),
                                      ('applied', 'running'), ('rejected', 'paused')):
                    with self.assertRaisesRegex(ValueError, 'current'):
                        observe(ui, foreign, status, state_code=state)
            self.assertEqual(store(path).state.ledger_head_hash, head)
            db = sqlite3.connect(target)
            try:
                create_tables(db)
                for click, status in ((first, 'applied'), (second, 'rejected')):
                    submit(db, click, status)
                    body = click['payload']
                    retry = store(path).record_ui_action(
                        control(), 'control', 'change', ui_instance_id=body['ui_instance_id'],
                        generated_event_id=body['generated_event_id'], action_request_id='tap',
                        requires_outcome=True)
                    self.assertEqual((retry['duplicate'], retry['event_id']), (True, click['event_id']))
                    submit(db, retry, status)
                observe(left, a, 'accepted')
                observe(right, b, 'timeout')
                with db:
                    db.execute('INSERT INTO results VALUES (?, ?, ?)', (b, 'rejected', 'paused'))
                before, rejected = pool.submit(recover, path, target, b, 'second').result(timeout=90)
                self.assertEqual((before['accepted_seen'], before['timeout_seen'], before['outcome']),
                                 (False, True, None))
                waiting, unchanged = pool.submit(recover, path, target, a).result(timeout=90)
                self.assertEqual((waiting['accepted_seen'], waiting['timeout_seen'], waiting['outcome']),
                                 (True, False, None))
                self.assertEqual(unchanged, waiting)
                with db:
                    db.execute('INSERT INTO results VALUES (?, ?, ?)', (a, 'applied', 'running'))
                prior, applied = pool.submit(recover, path, target, a).result(timeout=90)
                self.assertEqual(prior, waiting)
                self.assertCountEqual(db.execute('SELECT action FROM submissions'), [(a,), (b,)])
                self.assertEqual(db.execute('SELECT action FROM effects').fetchall(), [(a,)])
            finally:
                db.close()
            for root, action, result, ok, state in (('first', a, applied, True, 'running'),
                                                    ('second', b, rejected, False, 'paused')):
                restored = GenerativeUISession.restore(store(path), root)
                self.assertEqual(delivery_context(restored, action), result)
                self.assertIs(result['outcome']['applied'], ok)
                self.assertEqual(result['outcome']['state_code'], state)
                revision = restored.revise('下一步', control(), ui_instance_id=root + '-next')
                self.assertEqual(revision['payload']['outcome_event_id'], result['outcome_event_id'])
            self.assertEqual(store(path).state.ledger_event_count, 12)

    def test_reconcile_after_timeout(self):
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn')) as pool:
            for status in ('applied', 'rejected', None):
                with self.subTest(status=status), TemporaryDirectory() as folder:
                    self.scenario(pool, Path(folder), status)

    def scenario(self, pool, folder, status):
        path, target = folder/'state.json', folder/'target.sqlite3'
        ui, click = start(path)
        action = click['event_id']
        observed = 'running' if status == 'applied' else 'paused'
        db = sqlite3.connect(target)
        try:
            create_tables(db)
            db.execute('INSERT INTO results VALUES (?, ?, ?)', ('unrelated', 'applied', 'running'))
            submit(db, click, status)
            observe(ui, action, 'accepted')
            accepted = delivery_context(ui, action)
            self.assertTrue(accepted['accepted_seen'])
            self.assertFalse(accepted['timeout_seen'])
            self.assertIsNone(accepted['outcome'])
            with self.assertRaisesRegex(ValueError, 'awaiting'):
                ui.revise('提前修订', control())
            observe(ui, action, 'timeout')
            waiting = delivery_context(ui, action)
            self.assertEqual(waiting, dict(accepted, timeout_seen=True))
            # Even when the effect has committed, the first lookup has no receipt.
            first = pool.submit(recover, path, target, action).result(timeout=90)
            self.assertEqual(first, (waiting, waiting))
            with self.assertRaisesRegex(ValueError, 'already has an action'):
                ui.apply_action('control', 'change', ui_instance_id='first')
            duplicate = store(path).record_ui_action(
                control(), 'control', 'change', ui_instance_id='first',
                generated_event_id=ui.current.generated_event_id, action_request_id='tap',
                requires_outcome=True)
            self.assertEqual((duplicate['duplicate'], duplicate['event_id']), (True, action))
            submit(db, duplicate, status)
            if status:
                with db:
                    db.execute('INSERT INTO results VALUES (?, ?, ?)', (action, status, observed))
            before, after = pool.submit(recover, path, target, action).result(timeout=90)
            self.assertEqual(before, waiting)
            again = pool.submit(recover, path, target, action).result(timeout=90)
            self.assertEqual(again, (after, after))
            self.assertEqual(db.execute('SELECT action FROM submissions').fetchall(), [(action,)])
            self.assertEqual(db.execute('SELECT action FROM effects').fetchall(),
                             [(action,)] if status == 'applied' else [])
        finally:
            db.close()
        restored = GenerativeUISession.restore(store(path), 'first')
        self.assertEqual(delivery_context(restored, action), after)
        events = restored.revision_state.state.all_ledger_events()
        self.assertEqual([e['kind'] for e in events],
                         ['ui.generated', 'ui.rendered', 'ui.action', 'ui.delivery', 'ui.delivery']
                         + (['ui.outcome'] if status else []))
        changed = reference(['继续', '暂停'], '暂停')
        if not status:
            self.assertEqual(after, waiting)
            with self.assertRaisesRegex(ValueError, 'awaiting'):
                restored.revise('改为暂停', changed)
            return
        self.assertIs(after['outcome']['applied'], status == 'applied')
        self.assertEqual(after['outcome']['state_code'], observed)
        with self.assertRaisesRegex(ValueError, 'Refresh'):
            observe(ui, action, 'timeout')
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            observe(restored, action, 'rejected' if status == 'applied' else 'applied',
                    state_code=observed)
        revision = restored.revise('改为暂停', changed, ui_instance_id='second')
        self.assertEqual(revision['payload']['outcome_event_id'], after['outcome_event_id'])
        latest = GenerativeUISession.restore(store(path), 'first')
        self.assertEqual(latest.current.spec, changed)
        self.assertIsNone(latest.current.outcome)
        with self.assertRaisesRegex(ValueError, 'stale'):
            latest.apply_action('control', 'change', ui_instance_id='first')
        with self.assertRaisesRegex(ValueError, 'current'):
            observe(latest, action, status, state_code=observed)
        self.assertEqual(store(path).state.ledger_event_count, 7)

    def test_notice_order_and_duplicates(self):
        ui, click = start()
        action = click['event_id']
        for status in ('timeout', 'accepted', 'timeout', 'accepted'):
            observe(ui, action, status)
        self.assertEqual(ui.revision_state.state.ledger_event_count, 5)
        ctx = delivery_context(ui, action)
        self.assertTrue(ctx['timeout_seen'] and ctx['accepted_seen'])
        self.assertIsNone(ctx['outcome'])
        observe(ui, action, 'applied', state_code='running')
        with self.assertRaisesRegex(ValueError, 'resolved'):
            observe(ui, action, 'accepted')

    def test_malformed_and_unbound_observations(self):
        ui, click = start()
        action = click['event_id']
        for ref, status, state in [('other', 'accepted', None), (action, 'timeout', 'paused'),
                                   (action, 'unknown', None), (action, 'rejected', None)]:
            with self.assertRaises(ValueError):
                observe(ui, ref, status, state_code=state)
        self.assertEqual(ui.revision_state.state.ledger_event_count, 3)
