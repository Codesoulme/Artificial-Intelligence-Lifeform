import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import probe_spora_action_address as probe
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
