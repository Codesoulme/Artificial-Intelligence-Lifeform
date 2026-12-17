from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts import history_split_step as step
from scripts import score_history_split_step as score
from spora.integrated_open_base import NativeSPORAMemoryReader


def digest(x):
    return sha256(x.contiguous().numpy().tobytes()).hexdigest()


class SplitStepTests(unittest.TestCase):
    def setUp(self):
        self.reader = NativeSPORAMemoryReader(8, 8, .5).eval().requires_grad_(False)
        for site in self.reader.native_sites:
            site.read_out.weight.copy_(torch.eye(8))
            site.read_gate.weight.zero_()
            site.read_gate.bias.zero_()
        self.x = torch.zeros(1, 5, 8).half()
        self.expected = [(torch.eye(8)[None], torch.eye(8)[i:i+1]) for i in (1, 3)]

    def call(self, i):
        matrix, address = self.expected[i]
        return self.reader(self.x, [matrix], i, address)

    def test_first_step_pair_round_trip_without_language_weights(self):
        base = torch.nn.Identity()
        chat = SimpleNamespace(base=base, decoder=SimpleNamespace(reader=self.reader), organism=None)
        page = [(m[0], None, k.T.expand(-1, 64)) for m, k in self.expected]
        selected = [-k.double() for _, _, k in page]
        prompt = torch.arange(5)[None]

        def capture(chat, question, args, expected, *, limit):
            self.assertEqual(limit, 1)
            sites = []
            for i, (m, k) in enumerate(expected):
                x = self.call(i)
                sites.append(dict(address=digest(k), bank=digest(m), read=digest(k),
                                  residual=digest(x), norm=float(x.norm())))
            logits = torch.zeros(1, 1, 151936)
            logits[0, 0, 1] = x.sum()
            base(SimpleNamespace(logits=logits))
            p = logits[0, 0].double().softmax(-1)
            return dict(steps=1, prompt=digest(prompt), sites=sites, tokens=[int(p.argmax())],
                        logits=digest(logits)), (p, [])

        probe = SimpleNamespace(capture=capture, digest=digest)
        with TemporaryDirectory() as tmp, patch.object(step, 'addressed_memory_controls', return_value=({}, None)):
            path = Path(tmp) / 'pair.json'
            pair = step.sample(probe, chat, None, page, 0, selected, False, path)
            self.assertEqual(pair, step.sample(probe, chat, None, page, 0, selected, True, path))
            self.assertFalse(base._forward_hooks)
            score.verify_reads(pair, probe, prompt, page, selected)
            arms = {arm: deepcopy(pair) for arm in step.demand.CHANGES}
            for mode in step.MODES:
                arms['target'][mode] = deepcopy(pair['split' if mode == 'raw' else 'raw'])
            rows = {'test': arms}
            step.finish(path, rows)
            self.assertGreater(arms['target']['split']['tv'], 0.)
            step.progress.verify_scores(path, rows)

    def test_observed_vectors_cover_every_prompt_position_and_restore(self):
        before = [self.call(i) for i in range(2)]
        replacements = [-k.double() for _, k in self.expected]
        with step.observe_read(self.reader, self.expected, replacements, digest) as seen:
            for i in range(2):
                self.assertTrue(torch.equal(self.call(i), -before[i]))
        for i, (_, k) in enumerate(self.expected):
            self.assertEqual(seen[i], dict(raw=digest(k.expand(5, -1)), used=digest(-k.expand(5, -1)), positions=5))
            self.assertTrue(torch.equal(self.call(i), before[i]))

    def test_bad_read_rejected_and_method_restored(self):
        before = self.call(0)
        for sequence in [(1,), (0, 0), (0,)]:
            with self.assertRaises(ValueError):
                with step.observe_read(self.reader, self.expected, None, digest):
                    for i in sequence:
                        self.call(i)
            self.assertTrue(torch.equal(self.call(0), before))
        with self.assertRaises(ValueError):
            with step.observe_read(self.reader, self.expected[::-1], None, digest):
                self.call(0)
        self.assertTrue(torch.equal(self.call(0), before))

    def test_native_normalization_of_strided_page_columns(self):
        reader = NativeSPORAMemoryReader(90, 90, .5).eval().requires_grad_(False)
        rng = torch.Generator().manual_seed(566)
        expected = [(torch.eye(90)[None], torch.randn(90, 64, generator=rng)[:, 40][None])
                    for _ in range(2)]
        with step.observe_read(reader, expected, None, digest) as seen:
            for i, (mat, column) in enumerate(expected):
                self.assertFalse(column.is_contiguous())
                reader(torch.zeros(1, 5, 90), [mat], i, column.contiguous())
        self.assertEqual([row['positions'] for row in seen], [5, 5])

    def test_distance_uses_each_modes_own_baseline(self):
        traces = {arm: {mode: dict(prompt='p', sites=[dict(address=k) for k in (0, 1)])
                        for mode in step.MODES} for arm in step.demand.CHANGES}
        probs = {arm: dict(raw=torch.tensor([1., 0.]), split=torch.tensor([0., 1.])) for arm in traces}
        probs['later']['raw'] = torch.tensor([.25, .75])
        probs['later']['split'] = torch.tensor([.125, .875])
        step.compare(traces, probs)
        self.assertEqual([traces['later'][m]['tv'] for m in step.MODES], [.75, .125])
        traces['peer']['split']['sites'][1]['address'] = 0
        with self.assertRaises(ValueError):
            step.compare(traces, probs)

    def test_agreement_alone_does_not_validate_incomplete_or_inconsistent_runs(self):
        def trace():
            return dict(steps=1, tokens=[21], sites=[{}, {}], logits='a', tv=0.)
        rows = {label: {arm: {m: trace() for m in step.MODES} for arm in step.demand.CHANGES}
                for label in step.demand.SPLIT_LABELS}
        a = dict(reverse=False, rows=rows, source='s')
        b = dict(reverse=True, rows=rows, source='s')
        meta = dict(source='s')
        self.assertEqual(score.validate_pair(a, b, meta), rows)
        with self.assertRaises(ValueError):
            score.validate_pair(a, b, dict(source='other'))
        group = rows[step.demand.SPLIT_LABELS[0]]
        group['peer']['raw']['tv'] = .01
        with self.assertRaises(ValueError):
            score.validate_pair(a, b, meta)
        del group['peer']
        with self.assertRaises(ValueError):
            score.validate_pair(a, b, meta)

    def test_rebuilt_native_inputs_reject_wrong_vector_even_in_matching_archives(self):
        prompt = torch.arange(5)[None]
        page, selected = [], []
        traces = {mode: dict(sites=[], prompt=digest(prompt)) for mode in step.MODES}
        for i, (matrix, address) in enumerate(self.expected):
            keys = address.T.expand(-1, 64)
            page.append((matrix[0], None, keys))
            selected.append(-keys.double())
            for mode, trace in traces.items():
                raw = digest(address.expand(5, -1))
                used = raw if mode == 'raw' else digest(-address.expand(5, -1))
                trace['sites'].append(dict(address=digest(address), bank=digest(matrix), raw=raw, used=used,
                                           positions=5, matrix_read=digest(address), norm=1., residual='a'*64))
        probe = SimpleNamespace(digest=digest)
        score.verify_reads(traces, probe, prompt, page, selected)
        for field in ('address', 'positions', 'bank', 'used', 'raw', 'matrix_read'):
            wrong = deepcopy(traces)
            wrong['split']['sites'][1][field] = 'bad'
            with self.assertRaises(ValueError):
                score.verify_reads(wrong, probe, prompt, page, selected)
