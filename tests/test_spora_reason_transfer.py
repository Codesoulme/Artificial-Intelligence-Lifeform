import unittest

from scripts.audit_spora_reason_transfer import design, split_prefix
from scripts.score_spora_reason_transfer import answer, compare


class TransferTests(unittest.TestCase):
    def test_exchange_excludes_source_prompt_and_final(self):
        prompts = [[900+i] for i in range(16)]
        segments = [split_prefix([i+3, 2, i+100, 0], 2, 0) for i in range(16)]
        arms = design(prompts, segments)
        for i in range(16):
            self.assertEqual(arms['replay'][i], [900+i, i+3, 2])
            self.assertEqual(arms['relevant'][i], [900+i, ((i+2) % 4)+4*(i//4)+3, 2])
            self.assertEqual(arms['irrelevant'][i], [900+i, i+3+(1 if i%2 == 0 else -1), 2])
        with self.assertRaises(ValueError):
            design(prompts[:-1], segments)

    def test_empty_and_incomplete(self):
        for seq in ([], [1, 3, 0], [1, 2, 0], [2, 1, 0], [1, 2, 3, 2, 0], [1, 2, 0, 5]):
            with self.subTest(seq=seq), self.assertRaises(ValueError):
                split_prefix(seq, 2, 0)

    def test_exclude_both_directions_and_no_op(self):
        initial = list(range(16))
        exact = [False] + [True]*15
        outputs = [i ^ 2 for i in initial]
        prefixes = [[i] for i in initial]
        prefixes[3] = prefixes[1]
        prefixes[4].append(99)
        result = compare(prefixes, initial, initial, exact, outputs, initial, 2)
        self.assertEqual(result['paired']['n'], 14)
        self.assertEqual(result['identical_prefix']['n'], 2)
        self.assertEqual(result['changed_prefix']['n'], 12)
        self.assertEqual(result['equal_length']['n'], 10)
        self.assertEqual(result['equal_length']['correct'], 0)
        self.assertEqual(result['equal_length']['follows'], 10)

    def test_answer_must_close_once(self):
        class Tokenizer:
            def decode(self, seq, **kwargs):
                return ''.join(seq)

        box = r'\boxed{23}'
        self.assertEqual(answer([box, 0], Tokenizer(), 0), 23)
        for seq in ([box], [box, box, 0], [box, '</think>', 0], [0, box, 0]):
            self.assertIsNone(answer(seq, Tokenizer(), 0))
