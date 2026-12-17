from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import unittest
from unittest.mock import Mock

from scripts import score_history_split_answers as score


class AnswerTests(unittest.TestCase):
    def test_score_only_complete_body(self):
        tok = Mock()
        for text, result in [('豆浆</think>茶。', 'correct'), ('茶</think>豆浆', 'wrong'),
                             ('</think>第41条记录中提到的饮品是茶。', 'correct'),
                             ('茶', 'unresolved'), ('</think>茶或豆浆', 'unresolved'),
                             ('</think>茶</think>茶', 'unresolved')]:
            tok.decode.return_value = text
            self.assertEqual(score.grade([2, 1], tok, 1, '茶'), result)
        self.assertEqual(score.grade([2] * 96, tok, 1, '茶'), 'truncated')
        for ids in ([], [2], [1, 2, 1], [2] * 96 + [1], [True, 1]):
            with self.assertRaises(ValueError):
                score.grade(ids, tok, 1, '茶')

    def test_all_decode_positions_checked(self):
        calls = [[i, 16 if j == 0 else 1, 'native', 'replacement'] for j in range(4) for i in range(2)]
        check = score.experiment.validate_reads
        check(calls, 4, 16, 'split')
        for entries in (calls[:-1], calls[::-1], calls[:5] + [[1, 1, 'native', 'changed']] + calls[6:]):
            with self.assertRaises(ValueError):
                check(entries, 4, 16, 'split')
        with self.assertRaises(ValueError):
            check(calls, 4, 16, 'raw')

    def archive(self, reverse):
        direction = -1 if reverse else 1
        pairs = []
        for label in score.LABELS[::direction]:
            for arm in score.ARMS[::direction]:
                rows = {}
                for mode in score.MODES[::direction]:
                    rows[mode] = dict(tokens=[1], steps=1, prompt='p',
                                      sites=[dict(address='a', bank='b', read='r', norm=1.) for _ in range(2)],
                                      reads=[[i, 16, 'raw', mode] for i in range(2)])
                pairs.append(dict(mask=label, start=arm, rows=rows))
        return dict(pairs=pairs, reverse=reverse, question=score.QUESTION, manifest=score.MANIFEST,
                    prompt='p', limit=96, source=sha256(Path(score.experiment.__file__).read_bytes()).hexdigest())

    def test_order_coverage_and_reader_equality(self):
        a, b = self.archive(False), self.archive(True)
        self.assertEqual(len(score.verified_pairs(a, b)), 16)
        for field in ('address', 'read', 'bank'):
            x, y = deepcopy(a), deepcopy(b)
            for pair in (x['pairs'][0], y['pairs'][-1]):
                pair['rows']['split']['sites'][0][field] = 'wrong'
            with self.assertRaises(ValueError):
                score.verified_pairs(x, y)
        b['pairs'][0]['rows']['raw']['tokens'] = [3]
        with self.assertRaises(ValueError):
            score.verified_pairs(a, b)
        b['pairs'].pop()
        with self.assertRaises(ValueError):
            score.verified_pairs(a, b)
