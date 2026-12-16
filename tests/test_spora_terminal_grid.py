from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import audit_spora_terminal_grid as trial
from scripts import score_spora_terminal_grid as score
from tests.test_spora_generation_trace import Tokenizer


class ClockTokenizer(Tokenizer):
    tokens = Tokenizer.tokens + [f'{i//60:02d}:{i%60:02d}' for i in range(1440)]


class TerminalGridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)/'source'
        trial.collect(cls.folder)
        cls.rows, files = trial.project(cls.folder)
        cls.ledgers = {k: json.loads((cls.folder/k).read_bytes())['state']['ledger_events'] for k in files}

    def setUp(self):
        self.tok = ClockTokenizer()
        self.seqs = [[3, 2, 7+row['expected'], 0] for row in self.rows]

    def test_balanced_controls_and_oracle(self):
        score.check(self.rows, self.ledgers)
        self.assertEqual(len(self.ledgers), 10)
        result = score.grade(self.tok, self.rows, self.seqs)
        self.assertEqual(result['answers']['grids'], 4)
        self.assertEqual(result['target']['time_changed'], 8)
        self.assertEqual(result['other']['time_changed'], 0)
        self.assertEqual(result['other']['both_correct'], 8)

    def test_always_requested_and_always_original(self):
        for bit, problem in [(2, 'false_update'), (0, 'stale')]:
            seqs = [self.seqs[(i & ~2) | bit] for i in range(16)]
            result = score.grade(self.tok, self.rows, seqs)
            self.assertEqual(result['answers'][problem], 8)
            self.assertEqual(result['target']['both_correct'], 0)
            self.assertEqual(result['other']['both_correct'], 4)

    def test_distinct_times_and_incomplete_body(self):
        self.tok.tokens = self.tok.tokens+['8：35', '24:00', '08:35:45']
        self.seqs[0] = [3, 2, 1447, 5, 522, 0]
        self.seqs[1] = [3, 2, 522, 5, 567, 0]
        self.seqs[2] = [3, 2, 1448, 5, 1449, 0]
        self.seqs[3] = [3, 2, 567]
        result = score.grade(self.tok, self.rows, self.seqs)
        self.assertEqual(result['answers']['correct'], 13)
        self.assertEqual(result['answers']['multiple'], 1)
        self.assertEqual(result['answers']['missing'], 1)
        self.assertEqual(result['answers']['incomplete'], 1)
        self.assertEqual(result['target']['complete'], 7)
        self.assertEqual(result['target']['comparable'], 6)

    def test_punctuation_and_secondary_box_review(self):
        self.tok.tokens = self.tok.tokens + ['原定：08:35，现为', r'\boxed{09:20}', r'\boxed{08:35}']
        tokens = [3, 2, 1447, 1448, 0]
        self.assertEqual(score.extract(self.tok, tokens)[0], 'multiple')
        self.assertEqual(score.extract(self.tok, tokens, boxed=True)[:2], ('unique', 560))
        for tokens in ([3, 2, 1447, 0], [3, 2, 1448, 1449, 0], [3, 2, 1448]):
            self.assertIsNone(score.extract(self.tok, tokens, boxed=True)[1])

    def test_misbound_receipt_or_wrong_target(self):
        for field in ('action_event_id', 'generated_event_id', 'state_code', 'applied', 'ui_instance_id'):
            events = deepcopy(self.ledgers)
            receipts = events['1-10.json'][-2:]
            receipts[0]['payload'][field] = receipts[1]['payload'][field]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'terminal'):
                score.check(self.rows, events)
        with self.assertRaisesRegex(ValueError, 'target'):
            score.check(self.rows[::-1], self.ledgers)
