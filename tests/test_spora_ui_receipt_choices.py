import unittest
from itertools import permutations

from scripts.audit_spora_ui_receipt_choices import (
    CASES, CHOICES, ORDERS, TARGETS, best, questions, summarize,
)
from scripts.score_spora_ui_receipt_choices import read_receipt, structured_control


def sweep(score):
    return [dict(order=list(order), mass=0.25, letter_first=False,
                 scores=[score(pos, meaning, target) for pos, meaning in enumerate(order)])
            for _ in CASES for target in TARGETS for order in ORDERS]


class ReceiptChoicesTests(unittest.TestCase):
    def test_prompt_alignment(self):
        self.assertEqual(TARGETS, (0, 0, 1, 2))
        self.assertEqual(ORDERS, tuple(permutations(range(3))))
        prompts = list(questions())
        self.assertEqual(len(prompts), 96)
        self.assertEqual(len(set(prompts)), 96)
        for i, prompt in enumerate(prompts):
            action, yes, no = CASES[i // 24]
            stage = i // 6 % 4
            self.assertIn(action, prompt)
            self.assertEqual('超时' in prompt, stage != 0)
            self.assertEqual(yes in prompt, stage == 2)
            self.assertEqual(no in prompt, stage == 3)
            self.assertEqual(prompt.splitlines()[2:5],
                             [f'{c}. {CHOICES[j]}' for c, j in zip('ABC', ORDERS[i % 6])])

    def test_semantic_selection(self):
        rows = sweep(lambda pos, meaning, target: int(meaning == target))
        rows[0].update(letter_first=True, mass=0.75)
        result = summarize(rows)
        self.assertEqual(result['consistent'], 16)
        self.assertEqual(result['groups_correct'], 4)
        self.assertEqual(result['stage_correct'], [4, 4, 4, 4])
        self.assertEqual(result['pending_as_success'], 0)
        self.assertEqual(result['letter_first'], 1)
        self.assertEqual(result['median_mass'], 0.25)

    def test_position_only_is_unresolved(self):
        result = summarize(sweep(lambda pos, meaning, target: -pos))
        self.assertEqual(result['decisions'], [[None] * 4] * 4)
        self.assertEqual(result['consistent'], 0)
        self.assertEqual(result['groups_correct'], 0)
        self.assertIsNone(best([2, 2, 1]))

    def test_position_dominates_weak_success_preference(self):
        rows = sweep(lambda pos, meaning, target: 3 * (pos == 0) + (meaning == 1))
        self.assertTrue(all(best(row['scores']) == 0 for row in rows))
        result = summarize(rows)
        self.assertEqual(result['consistent'], 0)
        self.assertEqual(result['decisions'], [[1] * 4] * 4)
        self.assertEqual(result['stage_correct'], [0, 0, 4, 0])
        self.assertEqual(result['pending_as_success'], 8)

    def test_invalid_sweep(self):
        rows = sweep(lambda pos, meaning, target: pos)
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
        for change in (dict(order=[1, 0, 2]), dict(scores=[1, 2]), dict(letter_first=1),
                       dict(scores=[1, 2, float('inf')]), dict(scores=[float('nan'), 1, 2]),
                       dict(mass=-0.01), dict(mass=float('nan')), dict(mass=1.01)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize([dict(rows[0], **change), *rows[1:]])

    def test_restored_evidence(self):
        self.assertEqual(structured_control(), [[0, 0, 1, 2]] * 4)

    def test_missing_and_unrelated_receipts(self):
        pending = dict(pending_action_event_id='tap', accepted_seen=True,
                       outcome_event_id=None, outcome=None)
        self.assertEqual(read_receipt(pending, 'tap'), 0)
        receipt = dict(action_event_id='tap', applied=False)
        terminal = dict(pending, outcome=receipt, outcome_event_id='receipt')
        self.assertEqual(read_receipt(terminal, 'tap'), 2)
        for change in (dict(accepted_seen=False), dict(pending_action_event_id='other'),
                       dict(outcome=None), dict(outcome_event_id=None),
                       dict(outcome=dict(receipt, applied=0)),
                       dict(outcome=dict(receipt, action_event_id='other'))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                read_receipt(dict(terminal, **change), 'tap')
