from collections import Counter
import unittest

from scripts import audit_spora_time_answers as study


class TimeAnswerTests(unittest.TestCase):
    def test_single_number_is_not_a_substring_match(self):
        for text, expected in [('昨天小林乘坐2路公交车。', 'target'), ('二。', 'target'),
                               ('22号', 'other'), ('九号', 'distractor'), ('4号。', 'opposite'),
                               ('昨天不是2号', 'ambiguous'), ('可能是2号。', 'ambiguous'),
                               ('今天是2号。', 'ambiguous'), ('2号和4号', 'ambiguous'),
                               ('没有信息', 'no_number'), ('十号', 'other')]:
            self.assertEqual(study.number_result(text, True, 'old', ['2','4','9']), expected, text)
        self.assertEqual(study.number_result('2号', False, 'old', ['2','4','9']), 'truncated')

    def test_rotations_and_recency_are_counterbalanced(self):
        rows = list(study.fresh_cases())
        self.assertEqual(len(rows), 24)
        for (case, forward, a), (other, reverse, b) in zip(rows[::2], rows[1::2], strict=True):
            self.assertEqual(case, other)
            self.assertEqual((forward, reverse), ('forward', 'reverse'))
            self.assertEqual(a[:-1].split('，'), b[:-1].split('，')[::-1])
            self.assertNotIn(case['other'], a)
        counts = [Counter(c[k] for c, _, _ in rows) for k in ('old', 'new', 'other')]
        self.assertEqual(counts[0], counts[1])
        self.assertEqual(counts[1], counts[2])

    def cohort(self):
        for split, modes in [('dev', ('direct','fragment')), ('fresh', ('forward','reverse'))]:
            for i in range(12):
                for mode in modes:
                    if mode == 'fragment' and i == 1:
                        continue
                    for key in study.TIMES:
                        spec = dict(split=split, frame=i//3, rotation=i%3, mode=mode, key=key)
                        yield dict(spec=spec, assessment=dict(result='target', first_digit=False,
                                                              first_target=False, relative_target=False))

    def test_four_way_gate_is_not_pooled_accuracy(self):
        rows = list(self.cohort())
        for index in (-1, -5):
            rows[index]['assessment']['result'] = 'opposite'
        summary = study.summarize(rows)
        self.assertTrue(summary['numeric_gate'])
        self.assertEqual(summary['pairs']['fresh_all_four'], 10)
        self.assertEqual(summary['pairs']['fresh_left_only'], 2)
        rows[-9]['assessment']['result'] = 'truncated'
        self.assertFalse(study.summarize(rows)['numeric_gate'])

    def test_omission_or_repetition_fails(self):
        rows = list(self.cohort())
        for damaged in (rows[:-1], rows+[rows[0]], rows[:-4]):
            with self.assertRaises(ValueError):
                study.summarize(damaged)

    def test_incomplete_or_inconsistent_first_token(self):
        class Tok:
            eos_token_id = 0

            def __len__(self):
                return 20

            def decode(self, tokens, **kwargs):
                return ''.join(str(t) for t in tokens)

        tok = Tok()
        spec = dict(key='old', labels=[2,4,9], values=['2','4','9'])
        for tokens, probs in [([2], [.5,.2,.2]), ([2,0,0], [.5,.2,.2]), ([2,0], [.1,.4,.2]),
                              ([2,0], [.7,.6,.5]), ([2,0], [float('nan'),0.,0.])]:
            with self.assertRaises(ValueError):
                study.assess(spec, dict(tokens=tokens, first_probabilities=probs), tok)
