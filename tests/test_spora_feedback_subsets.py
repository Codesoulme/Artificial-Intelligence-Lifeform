from itertools import permutations
import unittest

import torch

from scripts import audit_spora_feedback_subsets as audit
from scripts.check_spora_feedback_subsets import first_failures


def fixture():
    rows = []
    for i in range(8):
        key = (i & -i).bit_length()-1
        # One path passes through both failed masks. The second question fails at an endpoint.
        answer = [int(i in (1, 3)), int(i == 7)]
        rows.append(dict(mask=i, key=[key, key], raw=answer, local=answer, nearest=[0, 0]))
    return rows


class SubsetTests(unittest.TestCase):
    def test_both_counts_equal_brute_force_even_when_failures_overlap(self):
        for failures in (set(), {1}, {1, 3}, set(range(1, 7))):
            rows = fixture()
            for row in rows:
                row['local'][0] = int(row['mask'] in failures)
            expected = sum((7 ^ (1 << a)) in failures or (1 << c) in failures
                           for a, _, c in permutations(range(3)))
            summary = audit.summarize(rows, [0, 0], 3)
            self.assertEqual(summary['edges'], 12)
            self.assertEqual(summary['local']['affected_orders'], expected)
            self.assertEqual(first_failures([i in failures for i in range(8)], 3), expected)
            self.assertEqual(summary['nearest']['affected_orders'], 0)

    def test_counts_new_losses_once_and_excludes_failed_endpoint(self):
        summary = audit.summarize(fixture(), [0, 0], 3)['local']
        self.assertEqual(summary['by_question'], [2, 0])
        self.assertEqual(summary['affected_orders'], 3)
        self.assertEqual(summary['new_losses'], 2)
        self.assertEqual(summary['same_key'], 2)
        self.assertEqual(summary['levels'][-1]['all_wrong_person'], 1)

    def test_reject_missing_states_and_impossible_reactivation(self):
        rows = fixture()
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            audit.summarize(rows[1:], [0, 0], 3)
        rows[7]['key'][0] = -1
        with self.assertRaisesRegex(ValueError, 'open the gate'):
            audit.summarize(rows, [0, 0], 3)

    def test_unsorted_keys_equal_scalar_reader_with_protected_query(self):
        x, y, z = torch.eye(3)
        params = (torch.eye(3), z[None], {'b': x, 'a': y})
        examples = [(None, 'b', None, 1), (None, 'a', None, 0)]
        tests = [(None, q, 0) for q in (x, y, z)]
        rows = audit.replay(params, examples, tests)
        self.assertEqual(rows, audit.replay(params, examples, tests, independent=True))
        self.assertEqual(rows[3]['key'], [0, 1, -1])
        for mask, row in enumerate(rows):
            support = dict(sorted((e[1], (e[3], ())) for i, e in enumerate(examples) if mask & (1 << i)))
            reader = audit.probe.roles.LocalRoles(*params, support)
            self.assertEqual(row['local'], [reader.read(q)['local'] for _, q, _ in tests])
