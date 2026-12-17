from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from scripts import history_reader_residual as audit


class ResidualTests(unittest.TestCase):
    def test_every_arm_has_exactly_one_change_including_two_key_fallback(self):
        for name, order in audit.ORDERS.items():
            rows = {arm: [audit.event(order, t, change=arm) for t in range(64)] for arm in audit.CHANGES}
            baseline = rows['baseline']
            self.assertEqual([r['key'] for r in baseline], list(order) * (64 // len(order)))
            if name == 'legacy':
                self.assertEqual([r['value'] for r in baseline], [(t // 2 + t % 2) % 8 for t in range(64)])
            for arm, t in [('target', 0), ('later', len(order)), ('peer', len(order) + 1)]:
                changes = [(i, k) for i, row in enumerate(rows[arm]) for k in row if row[k] != baseline[i][k]]
                self.assertEqual(changes, [(t, 'value')])
            for events in rows.values():
                last = {}
                for row in events:
                    key = row['key']
                    self.assertEqual(row['action'], 'correct' if key in last else 'new')
                    self.assertNotEqual(last.get(key), row['value'])
                    last[key] = row['value']

    def setUp(self):
        self.reader = audit.pinned.NativeSPORAMemoryReader(8, 8, .5).eval().requires_grad_(False)
        for site in self.reader.native_sites:
            site.read_out.weight.copy_(torch.eye(8))
            site.read_gate.weight.zero_()
            site.read_gate.bias.zero_()
        self.page = [(torch.eye(8), torch.zeros(8, 8), torch.eye(8)) for _ in range(2)]
        self.rev = dict(keys=list(range(8)), cursor=8, ridge=.01)
        self.current = SimpleNamespace(current=[torch.eye(8)[None]] * 2,
                                       current_addresses=[torch.eye(8)[:1]] * 2)

    def test_known_gate_and_strength_and_restoration(self):
        x = torch.zeros(1, 1, 8).half()
        m, k = torch.eye(8)[None], torch.eye(8)[:1]
        for i in range(2):
            raw, corrected = audit.residuals(self.reader, x, i, m, k, -k.double())
            self.assertTrue(torch.equal(raw, .25 * k[None]))
            self.assertTrue(torch.equal(corrected, -raw))
            with self.assertRaisesRegex(ValueError, 'Invalid replacement'):
                audit.residuals(self.reader, x, i, m, k, k.flatten())
            self.assertTrue(torch.equal(self.reader(x, [m], i, k).float(), raw))

    def test_unbound_inputs_never_call_reader(self):
        reader = Mock()
        expected = audit.bound.binding(self.page, self.rev)
        wrong = audit.bound.study.change(self.page, 'swap_five')
        for page, receipt in [(self.page, None), (wrong, expected)]:
            with self.assertRaises(audit.bound.UnboundPage):
                audit.measure(reader, self.current, page, self.rev, receipt, audit.hidden_inputs(8))
        reader.assert_not_called()

    def test_rejection_uses_the_original_reader_at_both_sites(self):
        self.page[0][2][:, 1] = self.page[0][2][:, 0]
        receipt = audit.bound.binding(self.page, self.rev)
        result = audit.measure(self.reader, self.current, self.page, self.rev, receipt, audit.hidden_inputs(8))
        self.assertTrue(result['fallback'])
        for raw, fixed in result['residuals'].values():
            self.assertTrue(torch.equal(raw, fixed))

    def test_distance_and_direction_are_separate(self):
        def sample(a, b):
            return dict(key=1, fallback=False, residuals={('fixed16', 0): (torch.tensor(a), torch.tensor(b))})
        baseline = sample(0, 0)
        self.assertEqual(audit.contrast(baseline, sample(2, -2))['fixed16'][5], [2., 2., -1.])
        self.assertEqual(audit.contrast(baseline, sample(2, 0))['fixed16'][5], [2., 0., None])
