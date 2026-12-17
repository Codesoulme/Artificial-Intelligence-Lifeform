import json
import unittest
from unittest.mock import Mock

from scripts.history_literal_audit import summarize


class LiteralTests(unittest.TestCase):
    def check_row(self, tokens, text, status='ambiguous', **changes):
        tok = Mock()
        tok.decode.return_value = text
        row = dict(question='谁喜欢喝什么？', expected=0, arm='off',
                   tokens=tokens, steps=len(tokens), status=status)
        row.update(changes)
        return summarize([row], tok, 0)

    def test_unfinished_mixed_mentions_without_memory(self):
        result = self.check_row([1] * 96, '茶或咖啡', 'truncated')
        self.assertEqual(result['totals'], {'truncated': 1})
        counts = result['diagnostics']['truncated:no_boundary']
        self.assertEqual(counts['target_with_other'], 1)
        self.assertEqual(counts['target_memory_off'], 1)

    def test_prefix_and_repeated_question_not_an_answer(self):
        result = self.check_row([1, 2, 0], '茶</think>谁喜欢喝什么？')
        counts = result['diagnostics']['ambiguous:body_started']
        self.assertEqual(counts['target:茶'], 1)
        self.assertEqual(counts['target_in_body'], 0)
        self.assertEqual(counts['question_in_body'], 1)
        self.assertNotIn('谁', json.dumps(result, ensure_ascii=False))

    def test_substring_and_repeated_boundary_do_not_promote(self):
        for text in ('</think>茶壶', '</think>不是茶', '</think>茶</think>茶'):
            with self.subTest(text=text):
                result = self.check_row([1, 0], text)
                self.assertEqual(result['totals'], {'ambiguous': 1})
                if text.count('</think>') > 1:
                    group = result['diagnostics']['ambiguous:multiple_boundaries']
                    self.assertNotIn('target_in_body', group)

    def test_strict_scores_and_invalid_stops(self):
        for value, label in ((0, 'correct'), (1, 'wrong')):
            result = self.check_row([1, 0], '</think>茶', '茶', expected=value)
            self.assertEqual(result['totals'], {label: 1})
        for tokens in ([1], [0, 1, 0], [1, 0]):
            with self.assertRaises(ValueError):
                self.check_row(tokens, '</think>茶', 'truncated')
