import unittest
from unittest.mock import patch

from scripts import audit_spora_temporal_contrasts as audit


class TemporalContrastTests(unittest.TestCase):
    def test_pairing_and_ground_truth(self):
        rows = audit.inputs()
        for a, b in zip(rows[:32], rows[32:], strict=True):
            self.assertEqual(a[1], b[1].replace('，', ''))
            self.assertEqual(a[2:4], b[2:4])
            self.assertLess(a[1].index('甲日'), a[1].index('乙日'))
        metrics = audit.trial.metric(rows, [r[2] for r in rows], [r[3] for r in rows])
        self.assertEqual(audit.paired(metrics['plain']['final'], metrics['comma']['final'])['groups'], 8)
        self.assertEqual(metrics['plain']['selected'][:4],
                         [['initial'], ['initial'], ['revision', 'other'], ['initial', 'revision']])

    def test_different_scenarios_can_fail_on_each_side(self):
        a, b = [True]*32, [True]*32
        a[2], b[6] = False, False
        self.assertEqual(audit.paired(a, b), dict(both=30, gained=1, lost=1, neither=0, groups=6))

    def test_references_are_actual_encoder_inputs(self):
        torch = audit.torch
        old = {str(i): v for i, v in enumerate(torch.eye(12))}
        with patch.object(audit.encoder, 'encode', return_value=torch.zeros(13, 20, 12)) as encode:
            with self.assertRaisesRegex(ValueError, 'Historical vectors'):
                audit.extract(['fresh'], old, None, {})
            self.assertEqual([s for s, _ in encode.call_args.args[0]['cases']], list(old)+['fresh'])
