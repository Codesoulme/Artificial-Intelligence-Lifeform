import unittest

import torch

from scripts import audit_spora_feedback_isolation as audit


class FeedbackIsolationTests(unittest.TestCase):
    def test_opposite_switches_cover_every_path_even_with_unrelated_bit(self):
        keys = torch.tensor([[-1, -1], [0, 0], [1, 1], [0, 1]] * 2)
        joint = torch.tensor([[0, 1]] * 8)
        single = torch.tensor([[0, 1], [0, 0], [1, 1], [0, 1]] * 2)
        result = audit.compare(keys, joint, single, torch.tensor([0, 1]), 3)
        self.assertEqual(result['patterns'], {
            '0': dict(bits=[0, 1], failed_masks=[2], count=2),
            '1': dict(bits=[0, 1], failed_masks=[1], count=2)})
        self.assertEqual(result['single']['orders'], 6)
        self.assertEqual(result['single']['affected'], 4)
        self.assertEqual(result['single']['edges']['switch']['common_losses'], 4)
        self.assertEqual(result['single']['edges']['off']['regressions'], 0)
        self.assertEqual(result['joint']['orders'], 0)

    def test_unstable_joint_and_incorrect_endpoint_are_separate(self):
        keys = torch.tensor([[-1, -1], [0, 0], [-1, -1], [0, 0]])
        joint = torch.tensor([[0, 2], [1, 2], [0, 2], [0, 2]])
        single = torch.tensor([[0, 2], [0, 1], [0, 2], [0, 1]])
        result = audit.compare(keys, joint, single, torch.tensor([0, 2]), 2)
        self.assertEqual(result['common'], 1)
        self.assertEqual(result['joint']['edges']['same']['regressions'], 1)
        self.assertEqual(result['single']['full_invented'], 1)
        self.assertEqual(result['single']['lost'], 2)
        self.assertEqual(result['single']['common_losses'], 0)
        with self.assertRaisesRegex(ValueError, 'unrelated'):
            audit.compare(keys, single, joint, torch.tensor([0, 2]), 2)

    def test_reject_incomparable_populations(self):
        keys = torch.tensor([[-1], [0]])
        y = torch.tensor([1])
        joint = torch.tensor([[1], [0]])
        with self.assertRaisesRegex(ValueError, 'parents'):
            audit.compare(keys, joint, joint.flip(0), y, 1)
        with self.assertRaisesRegex(ValueError, 'populations'):
            audit.compare(keys[:1], joint, joint, y, 1)

    def test_single_residual_table_matches_scalar_and_no_key_uses_parent(self):
        x, y, z = torch.eye(3)
        params = torch.eye(3), z[None], {'b': x, 'a': y}
        examples = [(None, 'b', None, 1), (None, 'a', None, 0)]
        tests = [(None, v, i) for i, v in enumerate((x, y, z))]
        support = {'b': (1, ('one',)), 'a': (0, ('two',))}
        keys = torch.tensor([[-1, -1, -1], [0, -1, -1], [-1, 1, -1], [0, 1, -1]])
        for verify in (True, False):
            actual, predictions = audit.isolated(params, examples, tests, support, keys, verify)
            self.assertTrue(torch.equal(actual, keys))
            self.assertEqual(predictions.tolist(), [[0, 1, 2], [1, 1, 2], [0, 0, 2], [1, 0, 2]])
