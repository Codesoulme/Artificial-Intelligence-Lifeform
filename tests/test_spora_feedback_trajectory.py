import unittest
from unittest.mock import patch

import torch

from scripts import audit_spora_feedback_trajectory as audit
from scripts.check_spora_feedback_trajectory import solve


class FeedbackTrajectoryTests(unittest.TestCase):
    def test_missing_and_never_recalled_are_not_successful_withdrawals(self):
        result = audit.transitions(['WCUU', '-C--', 'WWUU', 'CCCC', 'WCWW', 'WCU-'], True)
        self.assertEqual(result, dict(correct_when_allowed=5, observed_gain=3, baseline_incomplete=1,
                                      already_correct=1, not_demonstrated=1, unknown=1, incomplete=1,
                                      old_value=1, other_error=1, unstable=1))

    def test_control_loss_is_not_inferred_from_truncation(self):
        result = audit.transitions(['WC--', '?CCC', '-CWW', 'WWCC'], False)
        self.assertEqual((result['retained'], result['lost'], result['incomplete']), (1, 1, 1))
        self.assertEqual(result['not_demonstrated'], 1)

    def test_flat_total_can_hide_transient_failure(self):
        result = audit.stability([[1, 2, 0], [0, 1, 0], [1, 2, 0]], [1, 1, 0])
        self.assertEqual(result['correct'], [2, 2, 2])
        self.assertEqual(result['transient'], [0])
        self.assertEqual(result['failures'], [[], [0], []])
        self.assertEqual(result['wrong_assignment'], [0, 1, 0])
        with self.assertRaises(ValueError):
            audit.stability([[1], [], [1]], [1])

    def test_version_check_requires_both_git_blobs(self):
        old, now = {'a': audit.digest(b'old')}, {'a': audit.digest(b'new')}
        with patch.object(audit.subprocess, 'check_output', side_effect=[b'old', b'new']):
            audit.source_delta(old, now, 'previous', ['a'])
        with patch.object(audit.subprocess, 'check_output', side_effect=[b'old', b'unexpected']):
            with self.assertRaisesRegex(ValueError, 'Unrecognized'):
                audit.source_delta(old, now, 'previous', ['a'])
        with self.assertRaisesRegex(ValueError, 'Unexpected set'):
            audit.source_delta(old, dict(now, b='other'), 'previous', ['a'])

    def test_independent_refit_keeps_anchor_and_returns_to_parent(self):
        x, y, z = torch.eye(3)
        params = (torch.stack([x, y, z]), torch.stack([z, z]), {'a': x, 'b': y})
        tests = [(None, q, 0) for q in (x, y, z)]
        local, nearest, gate, _ = solve(params, [(None, 'a', None, 1), (None, 'b', None, 0)], tests)
        self.assertEqual(local.tolist(), [1, 0, 2])
        self.assertEqual(nearest.tolist(), local.tolist())
        self.assertEqual(gate.tolist(), [True, True, False])
        self.assertEqual(solve(params, [], tests)[0].tolist(), [0, 1, 2])
