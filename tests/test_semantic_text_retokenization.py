import unittest

from spora.semantic_text_writer import value_positions, value_positions_retokenized


class MergingTokenizer:
    tokens = {'A': 1, 'B': 2, 'C': 3, 'AB': 4}
    reverse = {value: key for key, value in tokens.items()}

    def encode(self, text, add_special_tokens=False):
        if text == 'AB':
            return [4]
        return [self.tokens[char] for char in text]

    def decode(self, ids, **kwargs):
        return ''.join(self.reverse[token] for token in ids)

    def __call__(self, text, **kwargs):
        import torch
        if text == 'ABC':
            return {'input_ids': torch.tensor([[4, 3]]), 'attention_mask': torch.ones(1, 2, dtype=torch.long),
                    'offset_mapping': torch.tensor([[[0, 2], [2, 3]]])}
        raise ValueError('Unexpected example')


class BoundaryRetokenizationTests(unittest.TestCase):
    def test_merged_boundary_retokenizes_without_changing_text(self):
        tokenizer = MergingTokenizer()
        with self.assertRaisesRegex(ValueError, 'not aligned'):
            value_positions(tokenizer, 'ABC', 'B')
        encoded, positions = value_positions_retokenized(tokenizer, 'ABC', 'B')
        self.assertEqual(encoded['input_ids'].tolist(), [[1, 2, 3]])
        self.assertEqual(positions, [1])
        self.assertEqual(encoded['attention_mask'].tolist(), [[1, 1, 1]])

    def test_rejects_missing_or_ambiguous_values(self):
        tokenizer = MergingTokenizer()
        for fact, value in (('ABA', 'A'), ('ABC', ''), ('ABC', 'X')):
            with self.assertRaisesRegex(ValueError, 'unique'):
                value_positions_retokenized(tokenizer, fact, value)


if __name__ == '__main__':
    unittest.main()
