import json
from dataclasses import replace
from itertools import product
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest

from scripts import probe_spora_action_address as probe
from scripts import spora_action_membership as membership
from tests.test_spora_generation_trace import Tokenizer


class Tokens(Tokenizer):
    def __init__(self):
        self.tokens = list(Tokenizer.tokens)

    def encode(self, text, **kwargs):
        if text.endswith('\n</think>'):
            return self.encode(text[:-9]) + self.encode('\n') + self.encode('</think>')
        if text not in self.tokens:
            self.tokens.append(text)
        return super().encode(text)


class AddressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)/'fixture'
        cls.tok = Tokens()
        probe.collect(cls.root, cls.tok)
        data = json.loads((cls.root/'result.json').read_bytes())
        cls.stages, cls.actions = data['stages'], data['actions']
        cls.key = probe.review.audit.Ed25519PublicKey.from_public_bytes(bytes.fromhex(data['public']))

    def lookup(self, stage, *, pins=None, expected=None, directory=probe.REGISTRY, phrase=probe.PHRASE):
        folder = self.root/stage
        service = probe.review.Review(folder/'isolated.jsonl', self.tok, self.key)
        heads = probe.review.Heads(**self.stages[pins or stage]['pins'])
        query = ('东', f'「{phrase}」现在几点开始？', 'reviewed')
        hit, = probe.address.lookup(folder/'ui.json', directory, service, heads, [query], expected=expected)
        return (hit, [hit.handle(*query)]) if hit else (None, [None])

    def test_permission_and_action_have_separate_lifetimes(self):
        initial, handle = self.lookup('allowed')
        self.assertIsNone(initial.schedule.applied)
        self.assertEqual(initial.schedule.start.minute, 540)
        with self.assertRaisesRegex(ValueError, 'Stale'):
            self.lookup('settled', expected=handle)
        settled, old = self.lookup('settled')
        self.assertTrue(settled.schedule.applied)
        self.assertEqual(settled.sources, initial.sources)
        self.assertEqual(settled.sources[0][0], self.stages['allowed']['pins']['decision'])
        replaced, new = self.lookup('replaced')
        self.assertFalse(replaced.schedule.applied)
        self.assertEqual(replaced.schedule.start.minute, settled.schedule.start.minute)
        self.assertNotEqual(settled.schedule.action, replaced.schedule.action)
        self.assertNotEqual(settled.sources, replaced.sources)
        self.assertNotEqual(old, new)
        self.assertEqual(self.lookup('restored', expected=new)[0], replaced)
        for stage in ('unsigned', 'superseded', 'conflict', 'withdrawn'):
            self.assertIsNone(self.lookup(stage)[0])
        for stage, stale in [('superseded', old), ('replaced', old), ('conflict', new), ('withdrawn', new)]:
            with self.assertRaisesRegex(ValueError, 'Stale'):
                self.lookup(stage, expected=stale)
        with self.assertRaises(ValueError):
            self.lookup('withdrawn', pins='restored')
        self.assertEqual(self.lookup('withdrawn', phrase='蓝晒工坊')[0].schedule, settled.schedule)
        self.assertEqual(self.lookup('settled', expected=old)[0], settled)

    def test_directory_and_scope(self):
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            self.lookup('allowed', directory=probe.REGISTRY[:-1])
        self.assertEqual(self.lookup('allowed'), self.lookup('allowed', directory=reversed(probe.REGISTRY)))
        for entry in self.stages.values():
            rows = [r for r in entry['rows'] if r['mode'] == 'reviewed']
            self.assertEqual([r['selected'] for r in rows[:9]], [0, 1, 2, 3, None, None, None, None, None])
            self.assertIsNone(rows[11]['selected'])
            self.assertFalse(any(r['sources'] for r in rows[:9]+rows[11:]))

    def test_single_name_is_not_a_negation_parser(self):
        self.assertIsNone(self.lookup('allowed', phrase='不是蓝晒工坊')[0])
        self.assertIsNone(self.lookup('allowed', phrase='蓝晒工坊」或「草木染工坊')[0])


class GrowingDirectoryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/'ui.json'
        self.journal = self.path.with_name('isolated.jsonl')
        self.directory = []
        self.first = self.add('编曲课', 600)
        self.second = self.add('合唱课', 700)
        self.tok = Tokens()
        self.key = probe.prior.Ed25519PrivateKey.generate()
        actions = [self.first, self.second]
        for encode, route in [(probe.address.source, probe.address.ROUTE),
                              (probe.address.growth_source, probe.address.GROWTH_ROUTE)]:
            probe.record_unresolved(self.journal, self.tok, encode('甲', '音乐时间', actions), route, count=1)
        head, self.book, records = probe.review.load(self.journal, self.tok)
        self.old, self.growing = records
        self.pins = probe.review.Heads(head, '', '')

    def add(self, name, minute):
        plan = probe.flow.Appointment(name, minute, minute+15)
        self.directory.append(('甲', plan))
        return probe.flow.request(self.path, plan)

    def service(self):
        return probe.review.Review(self.journal, self.tok, self.key.public_key())

    def approve(self, generation, action):
        ref, _ = self.book.submit(generation, 'correction', previous=None, text=action)
        self.pins = replace(self.pins, feedback=self.book.head)
        self.sign(ref, 'allow')
        return ref

    def sign(self, ref, decision):
        service = self.service()
        card = service.prepare(self.pins, ref, decision)
        signed = probe.simulation.simulate(service, self.pins, card, probe.address.fingerprint(card), self.key)
        pin, duplicate = service.accept(self.pins, signed)
        self.assertFalse(duplicate)
        self.pins = replace(self.pins, decision=pin)

    def read(self, *, directory=None, expected=None):
        query = ('甲', '「音乐时间」现在几点开始？', 'reviewed')
        hit, = probe.address.lookup(self.path, directory or self.directory, self.service(), self.pins,
                                    [query], expected=expected)
        return hit, [hit.handle(*query) if hit else None]

    def test_legacy_scope_never_expands(self):
        self.approve(self.old, self.first)
        hit, handle = self.read()
        self.assertEqual(hit.schedule.action, self.first)
        self.add('排球课', 800)
        self.assertIsNone(self.read()[0])
        with self.assertRaisesRegex(ValueError, 'Stale'):
            self.read(expected=handle)

    def test_addition_conflict_then_retraction(self):
        ref = self.approve(self.growing, self.first)
        hit, handle = self.read()
        self.assertEqual(hit.schedule.action, self.first)
        self.assertEqual(hit.sources, ((self.pins.decision, ref, 'correction'),))
        self.add('排球课', 800)
        self.assertEqual(self.read(expected=handle)[0], hit)
        moved = list(self.directory)
        moved[1] = ('乙', moved[1][1])
        self.assertIsNone(self.read(directory=moved)[0])
        collision = self.add('音乐时间', 900)
        self.assertIsNone(self.read()[0])
        with self.assertRaisesRegex(ValueError, 'Stale'):
            self.read(expected=handle)
        self.sign(ref, 'withdraw')
        current, _ = self.read()
        self.assertEqual(current.schedule.action, collision)
        self.assertFalse(current.sources)

    def test_additions_cannot_be_retroactive_targets(self):
        later = self.add('排球课', 800)
        self.approve(self.growing, later)
        with self.assertRaisesRegex(ValueError, 'Unbound'):
            self.read()

    def test_conflict_is_recomputed_and_withdrawal_survives_growth(self):
        self.approve(self.old, self.first)
        ref = self.approve(self.growing, self.second)
        self.assertIsNone(self.read()[0])
        self.add('排球课', 800)
        hit, handle = self.read()
        self.assertEqual(hit.schedule.action, self.second)
        self.sign(ref, 'withdraw')
        self.assertIsNone(self.read()[0])
        with self.assertRaisesRegex(ValueError, 'Stale'):
            self.read(expected=handle)

    def start_history(self):
        head = probe.flow.capture(self.path)
        for action in (self.first, self.second):
            head = membership.move(self.path, action, None, '甲', expected=head)
            if action == self.first:
                self.partial = head
        self.anchor = head
        request = probe.address.continuous_source('甲', '排练时间', [self.first, self.second], head)
        probe.record_unresolved(self.journal, self.tok, request, probe.address.CONTINUOUS_ROUTE, count=1)
        trace, self.book, records = probe.review.load(self.journal, self.tok)
        self.pins = replace(self.pins, trace=trace)
        self.approve(self.growing, self.first)
        self.ref = self.approve(next(reversed(records)), self.first)
        self.third = self.add('排球课', 810)
        self.current = membership.move(self.path, self.third, None, '甲', expected=probe.flow.capture(self.path))

    def lookup_pair(self, path, current, *, expected=None):
        queries = [('甲', f'「{phrase}」现在几点开始？', 'reviewed') for phrase in ('音乐时间', '排练时间')]
        hits = probe.address.lookup(path, self.directory, self.service(), self.pins, queries,
                                    current=current, expected=expected)
        return [h.schedule.action if h else None for h in hits], [
            h.handle(*q) if h else None for h, q in zip(hits, queries, strict=True)]

    def test_same_final_directory_different_history(self):
        self.start_history()
        original, handles = self.lookup_pair(self.path, self.current)
        self.assertEqual(original, [self.first, self.first])
        for i, action in enumerate((self.third, self.first, self.second)):
            path = self.path.with_name(f'branch-{i}.json')
            copyfile(self.path, path)
            away = membership.move(path, action, '甲', '乙', expected=self.current)
            with self.assertRaisesRegex(ValueError, 'inconsistent'):
                self.lookup_pair(path, away)
            returned = membership.move(path, action, '乙', '甲', expected=away)
            self.assertEqual(returned.count, self.current.count+2)
            if action == self.third:
                self.assertEqual(self.lookup_pair(path, returned, expected=handles), (original, handles))
            else:
                self.assertEqual(self.lookup_pair(path, returned)[0], [self.first, None])
                with self.assertRaisesRegex(ValueError, 'Stale action'):
                    self.lookup_pair(path, returned, expected=handles)
            with self.assertRaisesRegex(ValueError, 'Stale membership'):
                self.lookup_pair(path, self.current)
        self.sign(self.ref, 'withdraw')
        self.assertEqual(self.lookup_pair(self.path, self.current)[0], [self.first, None])

    def test_missing_history_and_inconsistent_boundary(self):
        self.start_history()
        with self.assertRaisesRegex(ValueError, 'receipt required'):
            self.lookup_pair(self.path, None)
        with self.assertRaisesRegex(ValueError, 'Stale membership write'):
            membership.move(self.path, self.first, '甲', '乙', expected=self.anchor)
        for action, before in [(self.first, '乙'), ('unknown', None), (self.second, None)]:
            with self.assertRaisesRegex(ValueError, 'transition'):
                membership.move(self.path, action, before, '丙', expected=self.current)
        self.assertEqual(probe.flow.capture(self.path), self.current)
        history = membership.Membership(probe.flow.store(self.path).state.all_ledger_events())
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            history.continuous(self.partial, '甲', [self.first])
        with self.assertRaisesRegex(ValueError, 'divergent'):
            history.continuous(replace(self.anchor, ledger_head_hash='a'*64), '甲', [self.first, self.second])
        with self.assertRaisesRegex(ValueError, 'Different group'):
            history.continuous(self.anchor, '甲', [self.first])


class IntervalTests(unittest.TestCase):
    def test_every_start_against_full_snapshots(self):
        # Independent oracle: intersect complete rosters from every possible start.
        actions = ('a', 'b', 'c')
        for transfers in product(actions, repeat=5):
            events = [dict(kind='ui.action', event_id=a) for a in actions]
            roster, snapshots = {}, []
            for action in actions + transfers:
                old = roster.get(action)
                roster[action] = 'B' if old == 'A' else 'A'
                head = membership.ReadReceipt(len(events)+1, f'{len(events)+1:064x}')
                events.append(dict(kind=membership.KIND, source='system', event_hash=head.ledger_head_hash,
                                   payload=dict(action=action, before=old, after=roster[action])))
                if len(roster) == 3:
                    snapshots.append((head, {a for a in actions if roster[a] == 'A'}))
            history = membership.Membership(events)
            for i, (head, original) in enumerate(snapshots):
                retained = set.intersection(*(group for _, group in snapshots[i:]))
                self.assertEqual(history.continuous(head, 'A', original), retained == original,
                                 (transfers, i))
