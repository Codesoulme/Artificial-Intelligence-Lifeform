from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.train_spora_ui_mode_adapter import ui_spec
from spora.generative_ui_protocol import parse_generative_ui
from spora.generative_ui_session import GenerativeUISession
from spora.generative_ui_terminal import render_terminal_ui
from spora.research_ui_delivery import delivery_context, observe, record_intent
from tests.test_generative_ui_delivery import create_tables, recover, submit
from tests.test_generative_ui_recovery import store


OPTIONS = ('09:00', '11:00', '14:00', 'Details')


def start(path=None, root='first', *, shared=None):
    ui = GenerativeUISession(shared if shared is not None else store(path))
    ui.begin('Select a time', ui_spec(OPTIONS), ui_instance_id=root)
    ui.render('terminal')
    click = ui.apply_action('choice-0', 'select-0', ui_instance_id=root,
                            action_request_id='tap', requires_outcome=True)
    observe(ui, click['event_id'], 'accepted')
    return ui, click


def choose(ui, action, index, request, previous=None):
    return record_intent(ui, action, f'choice-{index}', f'select-{index}',
                         request_id=request, previous=previous)


def restore(path):
    return GenerativeUISession.restore(store(path), 'first').model_context()


class ProjectionRetryTests(unittest.TestCase):
    def test_peer_receipt_allows_one_local_revision_without_dispatch(self):
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn')) as pool:
            for mine, peer in [('applied', 'rejected'), ('rejected', 'applied')]:
                with self.subTest(mine=mine), TemporaryDirectory() as folder:
                    path, target = Path(folder)/'state.json', Path(folder)/'target.sqlite3'
                    ui, click = start(path)
                    _, second = start(path, 'second')
                    action, remote = click['event_id'], second['event_id']
                    with closing(sqlite3.connect(target)) as db:
                        create_tables(db)
                        submit(db, click, mine)
                        submit(db, second, peer)
                        with db:
                            db.execute('INSERT INTO results VALUES (?, ?, ?)', (remote, peer, 'other'))
                    first = choose(ui, action, 1, 'one')
                    last = choose(ui, action, 2, 'two', first['event_id'])
                    receipt = observe(ui, action, mine, state_code='original')
                    old = delivery_context(ui, action)
                    proposal = ui.current.spec.as_dict()
                    nodes = old['spec']['root']['children']
                    proposal['root']['children'] = [nodes[2], nodes[-1]]
                    spec = parse_generative_ui(proposal)
                    before, after = pool.submit(recover, path, target, remote, 'second').result(timeout=90)
                    self.assertIsNone(before['outcome'])
                    self.assertIs(after['outcome']['applied'], peer == 'applied')
                    original = path.read_bytes()
                    with self.assertRaisesRegex(ValueError, 'Stale UI evidence'):
                        ui.revise('Selection', spec, ui_instance_id='next',
                                  intent_event_id=last['event_id'], expected_ledger_head=old['ledger_head'])
                    self.assertEqual(path.read_bytes(), original)
                    fresh = GenerativeUISession.restore(store(path), 'first')
                    new = delivery_context(fresh, action, retry_from=old)
                    self.assertNotEqual(old['ledger_head'], new['ledger_head'])
                    self.assertEqual(old, dict(new, ledger_head=old['ledger_head']))
                    event = fresh.revise('Selection', spec, ui_instance_id='next',
                                         intent_event_id=new['intent_event_id'], expected_ledger_head=new['ledger_head'])
                    self.assertEqual(event['payload']['outcome_event_id'], receipt['event_id'])
                    self.assertEqual(event['payload']['intent_event_id'], last['event_id'])
                    with self.assertRaisesRegex(ValueError, 'already revised'):
                        delivery_context(ui, action, retry_from=old)
                    cold = pool.submit(restore, path).result(timeout=90)
                    self.assertEqual(cold['spec']['root']['children'], [nodes[2], nodes[-1]])
                    self.assertEqual(cold['parent_intent_event_id'], last['event_id'])
                    self.assertIsNone(cold['pending_action'])
                    self.assertEqual(pool.submit(recover, path, target, remote, 'second').result(timeout=90),
                                     (after, after))
                    events = store(path).state.all_ledger_events()
                    self.assertEqual(sum(e['kind'] == 'ui.action' for e in events), 2)
                    self.assertEqual(sum(e['kind'] == 'ui.generated' for e in events), 3)
                    with closing(sqlite3.connect(target)) as db:
                        self.assertCountEqual(db.execute('SELECT action FROM submissions'), [(action,), (remote,)])
                        self.assertEqual(db.execute('SELECT action FROM effects').fetchall(),
                                         [(action if mine == 'applied' else remote,)])

    def test_unbound_or_invalid_peer_receipt_does_not_refresh(self):
        ui, click = start()
        shared = ui.revision_state
        _, second = start(root='second', shared=shared)
        action, remote = click['event_id'], second['event_id']
        choose(ui, action, 1, 'one')
        observe(ui, action, 'applied', state_code='done')
        old = delivery_context(ui, action)
        receipt = dict(action_event_id=remote, ui_instance_id='second', applied=False,
                       generated_event_id=second['payload']['generated_event_id'], state_code='no')
        for change in (dict(action_event_id='missing'), dict(ui_instance_id='third'),
                       dict(generated_event_id=click['payload']['generated_event_id']),
                       dict(applied=0), dict(state_code=''), dict(extra=True),
                       dict(source='model_inference'), dict(key='wrong')):
            with self.subTest(change=change):
                body = dict(receipt, **change)
                source = body.pop('source', 'system')
                key = body.pop('key', 'ui-outcome:' + body['action_event_id'])
                state = deepcopy(shared.state)
                state.append_ledger_event('ui.outcome', body, source=source, idempotency_key=key)
                with patch.object(shared, 'state', state), self.assertRaises(ValueError):
                    delivery_context(ui, action, retry_from=old)

    def test_multiple_peer_receipts_across_archive_and_duplicate(self):
        ui, click = start()
        shared = ui.revision_state
        other, second = start(root='second', shared=shared)
        third, last = start(root='third', shared=shared)
        action = click['event_id']
        choose(ui, action, 1, 'one')
        observe(ui, action, 'applied', state_code='done')
        old = delivery_context(ui, action)
        receipt = observe(other, second['event_id'], 'rejected', state_code='no')
        observe(third, last['event_id'], 'applied', state_code='yes')
        with TemporaryDirectory() as folder:
            state = shared.state
            state.compact_ledger(Path(folder), max_active_events=4, keep_events=1)
            fresh = GenerativeUISession.restore(shared, 'first')
            new = delivery_context(fresh, action, retry_from=old)
            self.assertEqual(new, dict(old, ledger_head=state.ledger_head_hash))
            altered = dict(old, outcome=dict(old['outcome'], applied=1))
            with self.assertRaisesRegex(ValueError, 'Stale UI projection'):
                delivery_context(fresh, action, retry_from=altered)
            # The low-level append only checks duplicate keys in the active tail.
            state.append_ledger_event('ui.outcome', receipt['payload'], source='system',
                                      idempotency_key=receipt['idempotency_key'])
            for snapshot in (old, new):
                with self.assertRaises(ValueError):
                    delivery_context(fresh, action, retry_from=snapshot)

    def test_own_receipt_and_intent_change_require_new_projection(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'state.json'
            ui, click = start(path)
            action = click['event_id']
            first = choose(ui, action, 1, 'one')
            pending = delivery_context(ui, action)
            with self.assertRaisesRegex(ValueError, 'Stale UI projection'):
                delivery_context(ui, action, retry_from=pending)
            observe(ui, action, 'applied', state_code='done')
            with self.assertRaisesRegex(ValueError, 'Stale UI projection'):
                delivery_context(ui, action, retry_from=pending)
            old = delivery_context(ui, action)
            other = GenerativeUISession.restore(store(path), 'first')
            middle = choose(other, action, 2, 'two', first['event_id'])
            choose(other, action, 1, 'three', middle['event_id'])
            self.assertEqual(delivery_context(ui, action)['desired'], old['desired'])
            with self.assertRaisesRegex(ValueError, 'Stale UI projection'):
                delivery_context(ui, action, retry_from=old)

    def test_mixed_tail_missing_file_and_write_after_refresh(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'state.json'
            ui, click = start(path)
            other, second = start(path, 'second')
            action, remote = click['event_id'], second['event_id']
            first = choose(ui, action, 1, 'one')
            observe(ui, action, 'applied', state_code='done')
            old = delivery_context(ui, action)
            observe(other, remote, 'timeout')
            snapshot = delivery_context(ui, action)
            observe(other, remote, 'rejected', state_code='no')
            with self.assertRaisesRegex(ValueError, 'Unverified UI ledger change'):
                delivery_context(ui, action, retry_from=old)
            with self.assertRaisesRegex(ValueError, 'Unverified UI ledger change'):
                delivery_context(ui, action, retry_from=dict(snapshot, ledger_head='absent'))
            latest = delivery_context(ui, action, retry_from=snapshot)
            writer = GenerativeUISession.restore(store(path), 'first')
            choose(writer, action, 2, 'two', first['event_id'])
            saved = path.read_bytes()
            with self.assertRaisesRegex(ValueError, 'Stale UI evidence'):
                ui.revise('Selection', ui_spec(OPTIONS), intent_event_id=latest['intent_event_id'],
                          expected_ledger_head=latest['ledger_head'])
            self.assertEqual(path.read_bytes(), saved)
            path.unlink()
            with self.assertRaisesRegex(ValueError, 'Missing UI delivery ledger'):
                delivery_context(ui, action, retry_from=latest)
            self.assertFalse(path.exists())


class PendingIntentTests(unittest.TestCase):
    def test_two_changes_restart_and_late_outcome(self):
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn')) as pool:
            for last in (0, 2):
                for status in ('applied', 'rejected', None):
                    with self.subTest(last=last, status=status), TemporaryDirectory() as folder:
                        path, target = Path(folder)/'state.json', Path(folder)/'target.sqlite3'
                        ui, click = start(path)
                        action = click['event_id']
                        with closing(sqlite3.connect(target)) as db:
                            create_tables(db)
                            submit(db, click, status)
                            first = choose(ui, action, 1, 'one')
                            observe(ui, action, 'timeout')
                            changed = choose(ui, action, last, 'two', first['event_id'])
                            self.assertTrue(choose(ui, action, 1, 'one')['duplicate'])
                            snapshot = delivery_context(ui, action)
                            self.assertEqual(snapshot['desired']['action']['payload']['intent'], OPTIONS[last])
                            self.assertEqual(snapshot['intent_event_id'], changed['event_id'])
                            self.assertEqual(snapshot['pending_action']['declared_payload']['intent'], OPTIONS[0])
                            self.assertIsNone(snapshot['outcome'])
                            self.assertEqual(pool.submit(recover, path, target).result(timeout=90), (snapshot, snapshot))
                            if status:
                                with db:
                                    db.execute('INSERT INTO results VALUES (?, ?, ?)', (action, status, 'day-1'))
                            before, after = pool.submit(recover, path, target).result(timeout=90)
                            self.assertEqual(before, snapshot)
                            self.assertEqual(after['desired'], snapshot['desired'])
                            self.assertEqual(after['intent_event_id'], changed['event_id'])
                            self.assertEqual(after['spec'], snapshot['spec'])
                            self.assertEqual(pool.submit(recover, path, target).result(timeout=90), (after, after))
                            fresh = GenerativeUISession.restore(store(path), 'first')
                            revision = dict(expected_ledger_head=after['ledger_head'],
                                            intent_event_id=after['intent_event_id'])
                            if status:
                                self.assertEqual(after['outcome']['action_event_id'], action)
                                self.assertIs(after['outcome']['applied'], status == 'applied')
                                # Host fixture only; a revision does not submit the new choice.
                                original = snapshot['spec']['root']['children']
                                proposal = fresh.current.spec.as_dict()
                                proposal['root']['children'] = [original[last], original[-1]]
                                spec = parse_generative_ui(proposal)
                                event = fresh.revise('New selection', spec, ui_instance_id='next', **revision)
                                self.assertEqual(event['payload']['outcome_event_id'], after['outcome_event_id'])
                                self.assertEqual(event['payload']['intent_event_id'], changed['event_id'])
                                fresh.render('terminal')
                                cold = pool.submit(restore, path).result(timeout=90)
                                self.assertEqual(cold, fresh.model_context())
                                self.assertEqual(cold['parent_intent_event_id'], changed['event_id'])
                                self.assertIsNone(cold['pending_action'])
                                self.assertEqual(cold['spec']['root']['children'], [original[last], original[-1]])
                                self.assertIn('[Details]', render_terminal_ui(spec))
                            else:
                                self.assertEqual(after, snapshot)
                                with self.assertRaisesRegex(ValueError, 'awaiting'):
                                    fresh.revise('Premature', ui_spec(OPTIONS), **revision)
                            self.assertEqual(db.execute('SELECT action FROM submissions').fetchall(), [(action,)])
                            self.assertEqual(db.execute('SELECT action FROM effects').fetchall(),
                                             [(action,)] if status == 'applied' else [])
                            events = store(path).state.all_ledger_events()
                            self.assertEqual(sum(e['kind'] == 'ui.action' for e in events), 1)
                            self.assertEqual(sum(e['kind'] == 'ui.intent' for e in events), 2)

    def test_late_competing_writer_cannot_publish_stale_intent(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'state.json'
            ui, click = start(path)
            action = click['event_id']
            first = choose(ui, action, 1, 'one')['event_id']
            observe(ui, action, 'rejected', state_code='unchanged')
            old = delivery_context(ui, action)
            other = GenerativeUISession.restore(store(path), 'first')
            last = choose(other, action, 2, 'two', first)['event_id']
            with self.assertRaisesRegex(ValueError, 'Stale UI evidence'):
                ui.revise('stale', ui_spec(OPTIONS), intent_event_id=first, expected_ledger_head=old['ledger_head'])
            new = delivery_context(ui, action)
            for pin in (None, first):
                with self.assertRaisesRegex(ValueError, 'intent reference'):
                    ui.revise('wrong', ui_spec(OPTIONS), intent_event_id=pin, expected_ledger_head=new['ledger_head'])
            with self.assertRaisesRegex(ValueError, 'intent reference'):
                ui.revise('missing head', ui_spec(OPTIONS), intent_event_id=last)
            ui.revise('current', ui_spec(OPTIONS), intent_event_id=last, expected_ledger_head=new['ledger_head'])
            with self.assertRaisesRegex(ValueError, 'already revised'):
                choose(other, action, 0, 'three', last)

    def test_wrong_session_unknown_choice_and_fork_leave_head_unchanged(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'state.json'
            left, a = start(path)
            right, b = start(path, 'other')
            first = choose(left, a['event_id'], 1, 'one')['event_id']
            second = choose(right, b['event_id'], 2, 'one')['event_id']
            original = path.read_bytes()
            for action, index, request, previous in ((b['event_id'], 0, 'two', first),
                                                     (a['event_id'], 2, 'one', None),
                                                     (a['event_id'], 2, 'two', None),
                                                     (a['event_id'], 2, 'two', second),
                                                     (a['event_id'], 9, 'two', first)):
                with self.assertRaises(ValueError):
                    choose(left, action, index, request, previous)
            self.assertEqual(path.read_bytes(), original)

    def test_restore_rejects_revision_missing_latest_choice(self):
        ui, click = start()
        action = click['event_id']
        choose(ui, action, 2, 'one')
        observe(ui, action, 'applied', state_code='booked')
        state = ui.revision_state.state
        initial = state.all_ledger_events()[0]['payload']
        legacy = dict(initial, state_version=1, parent_action_event_id=action,
                      outcome_event_id=ui.current.outcome_event_id, ui_instance_id='new')
        state.append_ledger_event('ui.generated', legacy, source='model_inference',
                                  idempotency_key='ui-generated:new')
        with self.assertRaisesRegex(ValueError, 'revision sequence'):
            GenerativeUISession.restore(ui.revision_state, 'first')

    def test_archive_keeps_retry_and_rejects_wrong_source(self):
        ui, click = start()
        action = click['event_id']
        first = choose(ui, action, 1, 'one')
        last = choose(ui, action, 2, 'two', first['event_id'])
        state = ui.revision_state.state
        with TemporaryDirectory() as folder:
            state.compact_ledger(Path(folder), max_active_events=4, keep_events=1)
            self.assertTrue(state.ledger_segments)
            self.assertEqual(choose(ui, action, 1, 'one'), dict(first, duplicate=True))
            self.assertEqual(delivery_context(ui, action)['intent_event_id'], last['event_id'])
            state.append_ledger_event('ui.intent', dict(last['payload'], previous=last['event_id'], request_id='bad'),
                                      source='model_inference', idempotency_key=f'ui-intent:{action}:bad')
            with self.assertRaisesRegex(ValueError, 'intent history'):
                GenerativeUISession.restore(ui.revision_state, 'first')

    def test_reject_mutated_spec_and_missing_ledger(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'state.json'
            ui, click = start(path)
            original = path.read_bytes()
            ui.current.spec.root.children[1].props['label'] = 'different'
            with self.assertRaises(ValueError):
                choose(ui, click['event_id'], 1, 'one')
            self.assertEqual(original, path.read_bytes())
            fresh = GenerativeUISession.restore(store(path), 'first')
            path.unlink()
            with self.assertRaisesRegex(ValueError, 'Missing UI intent ledger'):
                choose(fresh, click['event_id'], 1, 'one')
            self.assertFalse(path.exists())
