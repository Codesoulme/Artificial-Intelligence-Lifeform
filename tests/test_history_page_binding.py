from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from scripts import history_page_binding as audit


class HistoryBindingTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(619)
        self.page = [(torch.randn(3, 8, generator=rng), torch.zeros(3, 8), torch.eye(8))
                     for _ in audit.study.LAYERS]
        self.rev = dict(base='1' * 64, journal_tail='2' * 64, cursor=8, encoding=2,
                        keys=list(range(8)), ridge=.01)
        self.expected = audit.binding(self.page, self.rev)

    def test_checks_precede_solver(self):
        previous = [(m, prior, k[:, :4]) for m, prior, k in self.page]
        other = [(m + 1, prior, k) for m, prior, k in self.page]
        with patch.object(audit.study, 'read_both') as solver:
            rejected = audit.controls(self.page, self.rev, self.expected,
                                      (previous, dict(self.rev, cursor=4)), other)
            self.assertEqual(set(rejected), {'fp16', 'drift', 'swap', 'swap_five', 'swap_seventeen',
                                             'version', 'tail', 'missing', 'rollback',
                                             'other_matrix_5', 'other_matrix_17'})
            for fields in [dict(base='3' * 64), dict(keys=list(reversed(range(8)))),
                           dict(ridge=.02), dict(cursor=9)]:
                with self.assertRaises(audit.UnboundPage):
                    audit.checked_read(self.page, dict(self.rev, **fields), self.expected)
            self.page[1][1][0, 0] = 1
            with self.assertRaises(audit.UnboundPage):
                audit.checked_read(self.page, self.rev, self.expected)
            solver.assert_not_called()

    def test_solver_uses_checked_copy(self):
        original = self.page[0][0].clone()
        with patch.object(audit.study, 'read_both') as solver:
            audit.checked_read(self.page, self.rev, self.expected)
            supplied, ridge = solver.call_args.args
            self.page[0][0].zero_()
            self.assertTrue(torch.equal(supplied[0][0], original))
            self.assertEqual(ridge, self.rev['ridge'])

    def test_stability_gate_still_applies_after_binding(self):
        self.page[0][2][:, 1] = self.page[0][2][:, 0]
        expected = audit.binding(self.page, self.rev)
        selected, _, fallback = audit.checked_read(self.page, self.rev, expected)
        self.assertTrue(fallback)
        for result, (m, _, k) in zip(selected, self.page, strict=True):
            self.assertTrue(torch.equal(result, m.double() @ k.double()))

    def test_capture_observes_only_history_and_restores_writers(self):
        writes = [Mock(return_value=i) for i in range(2)]
        model = SimpleNamespace(memories=[SimpleNamespace(write_temporal=w) for w in writes])
        with self.assertRaisesRegex(ValueError, 'unit-gated'):
            with audit.capture(model) as columns:
                key = torch.tensor([[1., 2.]])
                for i, site in enumerate(model.memories):
                    for mode in (0, 1):
                        result = site.write_temporal(None, None, key, None, torch.ones(1),
                                                     torch.tensor([mode]), False)
                        self.assertEqual(result, i)
                key.zero_()
                self.assertEqual([torch.stack(x).tolist() for x in columns], [[[1., 2.]], [[1., 2.]]])
                site.write_temporal(None, None, key, None, torch.zeros(1), torch.tensor([1]), False)
        for site, write in zip(model.memories, writes, strict=True):
            self.assertIs(site.write_temporal, write)
            self.assertEqual(write.call_count, 2)

    def test_missing_or_mismatched_journal_never_replays(self):
        probe = SimpleNamespace(PINS=['a' * 64])
        with patch.object(audit.journal, 'load_journal', return_value=dict(digest='stale')):
            with self.assertRaises(audit.UnboundPage):
                audit.replay(audit.Path('.'), probe, None, 'forward', (), dict(journal='current'))

    def test_equal_content_is_not_freshness(self):
        older = dict(self.rev, journal_tail='9' * 64)
        old_digest = audit.binding(self.page, older)
        with self.assertRaises(audit.UnboundPage):
            audit.checked_read(self.page, older, self.expected)
        # If the caller supplies the old pin as well, local equality cannot detect rollback.
        self.assertFalse(audit.checked_read(self.page, older, old_digest)[2])
