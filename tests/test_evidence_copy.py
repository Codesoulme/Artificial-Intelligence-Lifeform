import unittest

import torch

from spora.memory_output import EvidenceCopyLogitsProcessor


class EvidenceCopyTests(unittest.TestCase):
    def test_low_evidence_mass_is_boosted_without_forcing_tokens(self):
        processor = EvidenceCopyLogitsProcessor(
            [1, 2],
            4,
            target_mass=0.4,
            strength=5.0,
        )
        scores = torch.tensor([[10.0, 0.0, 0.0, -10.0]])
        output = processor(torch.tensor([[0]]), scores)
        self.assertGreater(float(output[0, 1]), float(scores[0, 1]))
        self.assertGreater(float(output[0, 2]), float(scores[0, 2]))
        self.assertEqual(float(output[0, 0]), float(scores[0, 0]))
        self.assertGreater(processor.gates[0], 0.9)

    def test_high_evidence_mass_leaves_scores_unchanged(self):
        processor = EvidenceCopyLogitsProcessor(
            [1, 2],
            4,
            target_mass=0.4,
            strength=5.0,
        )
        scores = torch.tensor([[0.0, 10.0, 10.0, -10.0]])
        output = processor(torch.tensor([[0]]), scores)
        self.assertTrue(torch.equal(output, scores))
        self.assertEqual(processor.gates, [0.0])

    def test_invalid_evidence_inventory_is_rejected(self):
        with self.assertRaises(ValueError):
            EvidenceCopyLogitsProcessor([], 4)
        with self.assertRaises(ValueError):
            EvidenceCopyLogitsProcessor([4], 4)

    def test_masked_scores_are_accepted(self):
        processor = EvidenceCopyLogitsProcessor([1, 2], 4)
        scores = torch.tensor([[0.0, 0.0, 0.0, -float('inf')]])
        output = processor(torch.tensor([[0]]), scores)
        self.assertTrue(torch.isneginf(output[0, 3]))


if __name__ == '__main__':
    unittest.main()
