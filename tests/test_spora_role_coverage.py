import unittest
from types import SimpleNamespace

import torch

from scripts import audit_spora_role_coverage as audit


class RoleCoverageTests(unittest.TestCase):
    def test_exact_threshold_reconstructs_hidden_prediction(self):
        x = torch.ones(1)
        bank = SimpleNamespace(read=lambda x: torch.tensor([0., 2., 0.]))
        model = SimpleNamespace(base=torch.tensor([[1., 0., 0.]]), anchors=torch.zeros(1, 1),
                                keys=torch.tensor([[1e-6]]), units={'a': (None, bank)})
        cut = float(model.keys.item())
        self.assertEqual(audit.project(model, x, [0, cut, [[cut, 0]]]), ([0, 1], [True, False]))
        with self.assertRaises(ValueError):
            audit.project(model, x, [0, cut, [[cut, 1]]])
        model.keys.fill_(1.)
        self.assertEqual(audit.project(model, x, [0, cut, [[1., 1]]]), ([0, 1], [True, True]))
        with self.assertRaises(ValueError):
            audit.project(model, x, [0, cut, [[1., 0]]])

    def test_disjoint_errors_and_overlapping_rescues(self):
        outputs = torch.tensor([[1, 0, 0], [1, 0, 1], [2, 0, 1], [2, 0, 1], [0, 0, 0], [0, 1, 2]])
        eligible = torch.ones_like(outputs, dtype=torch.bool)
        eligible[3, 2] = False
        result = audit.summarize(outputs, eligible, outputs[:, 1], torch.ones(6, dtype=torch.long))
        for key in ('parent_only', 'either', 'unit_only', 'outside_only', 'uncovered', 'current', 'gained'):
            self.assertEqual(result[key], 1, key)
        self.assertEqual(result['rerank_only'], 2)
        self.assertEqual((result['eligible'], result['all']), (4, 5))

    def test_correct_output_outside_gate_cannot_be_current(self):
        with self.assertRaises(ValueError):
            audit.summarize(torch.tensor([[0, 1]]), torch.tensor([[True, False]]),
                            torch.tensor([1]), torch.tensor([1]))

    def test_pair_coverage_requires_both_and_distinguishes_shared_reader(self):
        outputs = torch.tensor([[[0, 1, 0], [0, 1, 1]], [[0, 1, 0], [0, 0, 0]]])
        eligible = torch.ones_like(outputs, dtype=torch.bool)
        eligible[0, 1, 2] = False
        result = audit.matched(outputs, eligible, outputs[:, :, 0], torch.tensor([[0, 1], [0, 1]]))
        self.assertEqual((result['eligible'], result['shared_eligible']), (1, 0))
        self.assertEqual((result['all'], result['shared_all']), (1, 1))
        self.assertEqual(result['current'], 0)

    def test_cross_topic_comparison_respects_family_and_skips_old_stories(self):
        groups = [g for g in [*audit.prior.topics.TEST, 'agency住处', 'agency职务', 'position住处',
                              'position职务', 'first', 'second'] for _ in range(24)] + ['old']*56
        gold = torch.tensor([0, 1, 2]*80 + [2]*56)
        current = gold.clone()
        current[[96, 120, 144]] = 1
        args = current[:, None], torch.ones(296, 1, dtype=torch.bool), current, gold
        result = audit.evaluate(groups, *args)
        self.assertEqual(result['pairs']['combined']['total'], 80)
        self.assertEqual(result['across_topics']['routing']['current'], 46)
        self.assertEqual(result['across_topics']['routing']['current_changes'], 1)
        groups[120] = groups[96]
        with self.assertRaises(ValueError):
            audit.evaluate(groups, *args)


if __name__ == '__main__':
    unittest.main()
