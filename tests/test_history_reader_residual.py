from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from scripts import history_reader_residual as audit
from scripts import history_demand as demand


class ResidualTests(unittest.TestCase):
    def test_split_regression_requires_original_baseline_and_shared_prefix(self):
        refs = {name: dict(journal=name, receipts={n: name + n for n in ('8', '32', '64')})
                for name in demand.SPLIT_LABELS}
        pairs = {f'{name}-{arm}': deepcopy(ref) for name, ref in refs.items() for arm in demand.CHANGES}
        name = demand.SPLIT_LABELS[-1]
        pairs[f'{name}-later']['receipts']['64'] = 'changed'
        demand.check_pairs(pairs, refs)
        for arm, n in [('baseline', '64'), ('target', '8'), ('peer', '32')]:
            trial = deepcopy(pairs)
            trial[f'{name}-{arm}']['receipts'][n] = 'wrong'
            with self.assertRaises(audit.bound.UnboundPage):
                demand.check_pairs(trial, refs)
        pairs[f'{name}-baseline']['journal'] = 'wrong'
        with self.assertRaises(audit.bound.UnboundPage):
            demand.check_pairs(pairs, refs)

    def test_matched_suffix_changes_leave_all_other_events_untouched(self):
        probe = SimpleNamespace(KEYS=(6, 22, 35, 51, 16, 27, 42, 10))
        model = SimpleNamespace(config=SimpleNamespace(key_count=64))
        orders = list(demand.orders(probe, model))
        self.assertEqual(len(orders), 4)
        for _, order in orders:
            baseline = [demand.event(order, t, change='baseline') for t in range(64)]
            for arm, pos in [('target', 40), ('later', 44), ('peer', 45)]:
                rows = [demand.event(order, t, change=arm) for t in range(64)]
                self.assertEqual([(i, k) for i, row in enumerate(rows) for k in row
                                  if baseline[i][k] != row[k]], [(pos, 'value')])
                self.assertEqual(rows[pos]['key'] == rows[40]['key'], arm != 'peer')
                for i in range(4, 64):
                    self.assertNotEqual(rows[i]['value'], rows[i - 4]['value'])

    def test_selected_column_and_native_fallback(self):
        selected = [-torch.eye(8)] * 2
        for fallback in (True, False):
            results = audit.read_column(self.reader, self.current, self.page, selected, fallback,
                                        {'x': torch.zeros(1, 1, 8)}, 6)
            for raw, fixed in results.values():
                self.assertTrue(torch.equal(raw, .25 * torch.eye(8)[None, 6:7]))
                self.assertTrue(torch.equal(fixed, raw if fallback else -raw))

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
