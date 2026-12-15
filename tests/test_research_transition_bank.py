import unittest

import torch

from scripts.audit_spora_transition_bank import compare
from spora.research_transition_bank import TransitionBank


class TransitionBankTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(10, 5, generator=torch.Generator().manual_seed(21))
        self.items = [((f'a{i}', f'b{i}'), v, (1 if i % 2 else -1, 1 if i % 3 else -1))
                      for i, v in enumerate(self.x)]

    def test_incremental_and_exclusion_agree_with_rebuild(self):
        model = TransitionBank.empty(5)
        self.assertIsNone(model.score(self.x))
        for i, item in enumerate(self.items):
            parent = model
            model = model.append(*item)
            self.assertEqual(parent.coefficients.numel(), 2*i)
            self.assertEqual(model.coefficients.numel(), 2*(i+1))
            self.assertLess(compare(model, self.x), 1e-9)
            self.assertIs(model.append(*item), model)
        subset = model.without(['b5', 'a2'])
        rebuilt = TransitionBank.empty(5)
        for i, item in enumerate(self.items):
            if i not in (2, 5):
                rebuilt = rebuilt.append(*item)
        self.assertEqual(subset.sources, rebuilt.sources)
        torch.testing.assert_close(subset.score(self.x), rebuilt.score(self.x))
        emptied = model.without([f'b{i}' for i in range(10)])
        self.assertIsNone(emptied.score(self.x))
        self.assertEqual(emptied.keys.numel(), 0)
        torch.testing.assert_close(emptied.append(*self.items[0]).keys, model.keys[:1])

    def test_invalid_or_conflicting_evidence(self):
        model = TransitionBank.empty(5).append(*self.items[0])
        for pair in [('a0', 'b1'), ('a2', 'a2'), ('a2', ''), ('a3',), ('a0', 'b0')]:
            with self.assertRaises(ValueError):
                model.append(pair, self.x[1], (1, -1))
        for target in [(0, 1), (True, 1), (1,)]:
            with self.assertRaises(ValueError):
                model.append(('x', 'y'), self.x[2], target)
        with self.assertRaises(ValueError):
            model.without(['unknown'])
        for value in (torch.zeros(5), torch.ones(4), torch.full((5,), float('nan'))):
            with self.assertRaises(ValueError):
                model.append(('x', 'y'), value, (-1, 1))
