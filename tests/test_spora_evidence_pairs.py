import unittest

from scripts.audit_spora_evidence_pairs import check_pairs, rows
from scripts.score_spora_evidence_pairs import grade, summarize


class EvidenceTests(unittest.TestCase):
    def test_design(self):
        cases = list(rows())
        self.assertEqual(len({c['question'] for c in cases}), 16)
        for i, case in enumerate(cases):
            self.assertEqual((case['case'], case['key'], case['nuisance']), (i//4, i//2 % 2, i % 2))
            self.assertEqual(case['expected'], case['fixed'] + case['relevant'])
            self.assertNotIn(str(case['expected']), case['question'])
        prompts = [[c['case'], c['fixed'], c['relevant'], c['distractor']] for c in cases]
        check_pairs(prompts)
        for index, row in ((1, prompts[0]), (1, prompts[1]+[1]), (3, [0, 13, 27, 59]),
                           (1, [0, 12, 24, 59]), (2, [0, 13, 24, 60])):
            with self.subTest(index=index, row=row), self.assertRaises(ValueError):
                check_pairs(prompts[:index] + [row] + prompts[index+1:])

    def test_grade_separates_body_and_spoken_equations(self):
        row = next(rows())
        parsed = dict(status='observed', ended=True, reasoning='13个加上24个，等于37',
                      answer=r'13 \text{个} + 24 = 37 \boxed{37}')
        result = grade(row, parsed)
        self.assertTrue(result['spoken'] and result['equation'] and result['correct'])
        wrong = grade(row, dict(parsed, reasoning='51减去13，等于38'))
        self.assertTrue(wrong['correct'] and wrong['other_minus_fixed'])
        self.assertFalse(wrong['spoken'])
        self.assertTrue(grade(row, dict(parsed, reasoning='...'))['missing'])
        self.assertFalse(grade(row, dict(parsed, answer=r'\boxed{37}'))['equation'])
        for change in (dict(ended=False), dict(status='ambiguous'),
                       dict(answer=r'\boxed{37} \boxed{36}')):
            self.assertIsNone(grade(row, dict(parsed, **change))['number'])

    def test_response_is_not_correctness(self):
        data = [dict(number=c['expected'], complete=True, correct=True, spoken=True,
                     equation=True, other_minus_fixed=False, missing=False) for c in rows()]
        sequences = [[c['number']] for c in data]
        before = summarize(data, sequences)
        self.assertEqual(before['correct']['groups'], 4)
        self.assertEqual(before['key']['changed'], 8)
        self.assertEqual(before['noise']['identical_sequences'], 8)
        data[0].update(number=99, correct=False)
        sequences[0] = [99]
        after = summarize(data, sequences)
        self.assertEqual(after['key']['changed'], 8)
        self.assertEqual(after['correct']['key_both'], 7)
        self.assertEqual(after['correct']['noise_both'], 7)
        self.assertEqual(after['correct']['groups'], 3)
        self.assertEqual(after['noise']['changed'], 1)
        data[0]['number'] = None
        self.assertEqual(summarize(data, sequences)['key']['comparable'], 7)
        with self.assertRaises(ValueError):
            summarize(data[:-1], sequences)
