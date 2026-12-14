import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts.deepseek_spora_general_subject_locator import extract, pack


class GeneralSubjectLocatorTests(unittest.TestCase):
    def test_training_targets_and_no_entity(self):
        rows = [{'features': torch.zeros(3, 4), 'mask': torch.ones(3, dtype=torch.bool),
                 'subject_mask': torch.tensor([False, True, True]), 'gold': torch.tensor([False, True, False]),
                 'representable': True, 'row': {'label': 1}},
                {'features': torch.zeros(2, 4), 'mask': torch.ones(2, dtype=torch.bool),
                 'subject_mask': torch.ones(2, dtype=torch.bool), 'gold': torch.zeros(2, dtype=torch.bool),
                 'representable': True, 'row': {'label': None}}]
        _, mask, targets, usable = pack(rows)
        self.assertEqual(targets.tolist(), [5, 0])
        self.assertFalse(bool(mask[0, 0]))
        self.assertTrue(bool(usable.all()))

    def test_left_padding_keeps_last_subject_tokens(self):
        vectors = torch.zeros(1, 2, 5, 2)
        masks = torch.tensor([[False, False, True, True, True]])
        offsets = torch.tensor([[[0, 0], [0, 0], [0, 0], [3, 4], [4, 5]]])
        starts = torch.tensor([3])
        rows = [{'text': '小林', 'label': 1, 'left': 0, 'right': 2}]
        with patch('scripts.deepseek_spora_general_subject_locator.route.feature_batch',
                   return_value=(vectors, masks, offsets, starts)):
            result = extract(SimpleNamespace(base=None, tokenizer=None), rows)[0]
        self.assertEqual(len(result['mask']), 5)
        self.assertTrue(result['representable'])
        self.assertEqual(result['gold'].tolist(), [False, False, False, True, True])


if __name__ == '__main__':
    unittest.main()
