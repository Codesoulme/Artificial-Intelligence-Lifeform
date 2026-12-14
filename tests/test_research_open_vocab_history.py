import unittest

import torch

from spora.research_open_vocab_history import OpenVocabularyHistory
from spora.temporal import TemporalConfig, TemporalSPORA


class OpenVocabularyHistoryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(54)
        self.model = TemporalSPORA(TemporalConfig(width=32, layers=2, heads=2, memory_layers=(0, 1),
                                                   memory_width=64, history_writer='rls',
                                                   current_address='orthogonal', time_count=2)).eval()
        self.history = OpenVocabularyHistory(self.model, 3, max_pages=2)

    def test_rewrite_clears_unused_positions_and_keeps_completed_page(self):
        old, other, new = torch.randn(3, 64), torch.randn(3, 64), torch.randn(3, 64)
        new[2].zero_()
        first = self.history.write(7, old)
        self.history.write(9, other)
        completed = self.history.read(7, first).clone()
        latest = self.history.write(7, new)
        self.assertEqual((first, latest, len(self.history.pages)), (0, 2, 2))
        torch.testing.assert_close(self.history.read(7), new, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(self.history.read(9), other, atol=2e-6, rtol=2e-6)
        self.assertTrue(torch.equal(self.history.read(7, first), completed))

    def test_reopen_preserves_address_and_all_read_vectors(self):
        for key in (7, 9, 7):
            self.history.write(key, torch.randn(3, 64))
        other = OpenVocabularyHistory.restore(self.model, self.history.snapshot())
        for key, event in ((7, None), (9, None), (7, 0), (9, 1), (7, 2)):
            self.assertTrue(torch.equal(other.read(key, event), self.history.read(key, event)))
        self.assertIsNone(other.read(8))
        self.assertIsNone(other.read(9, 0))
        self.assertIsNone(other.read(7, 3))
        self.assertEqual(other.write(7, torch.zeros(3, 64)), 3)
        with self.assertRaises(ValueError):
            other.write(7, torch.zeros(3, 64))
        self.assertEqual(len(other.owners), 4)
