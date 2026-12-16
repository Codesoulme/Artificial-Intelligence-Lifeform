import unittest

from scripts import audit_spora_correction_cube as cube
from scripts.score_spora_correction_cube import recount


class CorrectionCubeTests(unittest.TestCase):
    def test_independent_day_lookup(self):
        questions = set()
        for i, case in enumerate(cube.fixtures()):
            person, item, unit, old, other, current, _ = case
            events = cube.base.build(case)
            rows = [r for r in cube.base.plans(case, events) if r['mode'] == 'raw' and r['kind'] == 'single']
            before, after = rows
            self.assertEqual((before['expected'], after['expected']), (old, current))
            self.assertEqual((before['sources'], after['sources']), (['甲'], ['丙']))
            self.assertEqual([e['payload']['request']['value'] for e in events], list(map(str, (old, other, current))))
            for row in rows:
                visible = [e['event_id'] for e in events[:row['stage']+2]]
                value, field, _ = cube.scoring.target(dict(row, visible=visible), events)
                self.assertEqual((value, field), (row['expected'], unit))
            self.assertIn(person + item, after['text'])
            self.assertEqual(before['text'].splitlines()[-1], after['text'].splitlines()[-1])
            questions.add(after['text'])
            levels = cube.CASES[i//8][3:]
            self.assertEqual(tuple(pair[k] for pair, k in zip(levels, cube.KEYS[i%8], strict=True)), case[3:6])
        self.assertEqual(len(questions), 32)
        self.assertTrue(set(cube.CASES[0][3:]).isdisjoint(cube.CASES[2][3:]))

    def test_all_edges_are_checked(self):
        batch = [[0, a, 2, b, c] for a, b, c in cube.KEYS]
        cube.check_inputs(batch)
        for last in ([], batch[0], batch[6], [0, 1, 2, 1, 3], [1, 1, 2, 1, 1]):
            with self.subTest(last=last), self.assertRaises(ValueError):
                cube.check_inputs(batch[:-1] + [last])
        with self.assertRaises(ValueError):
            cube.check_inputs([[sum(key)] for key in cube.KEYS])

    def test_tracking_not_just_change(self):
        rows = [dict(zip(cube.FACTORS, case[3:6], strict=True)) for case in list(cube.fixtures())[:8]]
        for name in cube.FACTORS:
            numbers = [r[name] for r in rows]
            score = cube.measures(rows, numbers)
            self.assertEqual(score['all_correct'], name == 'current')
            self.assertEqual(score[name], 8)
            for axis in cube.FACTORS:
                correct = 4 if name == 'current' else 0
                changed = 4 if name == axis else 0
                self.assertEqual(score[axis+'_pairs'],
                                 dict(comparable=4, changed=changed, correct=correct, follows=changed))
        reversed_answers = [r['current'] for r in reversed(rows)]
        wrong = cube.measures(rows, reversed_answers)['current_pairs']
        self.assertEqual(wrong, dict(comparable=4, changed=4, correct=0, follows=0))
        constant = cube.measures(rows, [0]*8)
        self.assertEqual(constant['old_pairs'], dict(comparable=4, changed=0, correct=0, follows=0))

    def test_missing_numbers_not_counted_as_invariance(self):
        rows = [dict(zip(cube.FACTORS, case[3:6], strict=True)) for case in list(cube.fixtures())[:8]]
        numbers = [r['current'] for r in rows]
        numbers[0] = None
        score = cube.measures(rows, numbers)
        self.assertEqual((score['unresolved'], score['current'], score['all_correct']), (1, 7, False))
        for axis in cube.FACTORS:
            self.assertEqual(score[axis+'_pairs']['comparable'], 3)
            self.assertEqual(score[axis+'_pairs']['correct'], 3)
        with self.assertRaises(ValueError):
            cube.measures(rows, numbers[:-1])

    def test_value_based_check_after_permutation(self):
        facts = [case[3:6] for case in list(cube.fixtures())[:8]]
        rows = [dict(zip(cube.FACTORS, triple, strict=True)) for triple in facts]
        numbers = [None, 38, 23, 27, 56, 34, 34, 0]
        mixed = [(facts[i], numbers[i]) for i in (3, 6, 7, 5, 2, 4, 0, 1)]
        self.assertEqual(recount(mixed), cube.measures(rows, numbers))
        with self.assertRaises(ValueError):
            recount(mixed[:-1] + [mixed[0]])
