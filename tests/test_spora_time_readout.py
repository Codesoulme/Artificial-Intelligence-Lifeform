import unittest

from scripts import audit_spora_time_readout as study
from scripts.verify_spora_time_examples import explicit_value


class Tok:
    eos_token_id = 0

    def __len__(self):
        return 100

    def decode(self, ids, **kwargs):
        return ''.join(map(str, ids))


class ReadoutTests(unittest.TestCase):
    def test_secondary_readout_is_not_last_number_or_explanation_verification(self):
        self.assertEqual(explicit_value('昨天是3号。今天是8号。答案：8号'), '8')
        self.assertEqual(explicit_value(r'3 + 1 = 8。答案：\boxed{8}'), '8')
        self.assertEqual(explicit_value(r'在第\boxed{4}组。'), '4')
        for text in ['今天是8号。', '答案：不是8号。', '答案：18号。', '答案：2或3',
                     r'\boxed{2}。答案：3', r'\boxed{2}或\boxed{3}']:
            self.assertIsNone(explicit_value(text))

    def test_only_extend_truncated_original_preserving_prefix(self):
        prefix = [3]*24
        self.assertEqual(study.continuation(Tok(), prefix, [4,0]), ('3'*24+'4', True))
        self.assertEqual(study.continuation(Tok(), [3,0], []), ('3', True))
        self.assertIsNone(study.continuation(Tok(), None, []))
        for original, tail in [(prefix, []), ([3,0],[2]), (None,[4]), (prefix,[4]),
                               (prefix,[0,1]), (prefix,[101,0]), (prefix,[1]*49), ([3],[4,0])]:
            with self.assertRaises(ValueError):
                study.continuation(Tok(), original, tail)

    def test_stems_do_not_copy_the_value_or_day(self):
        for stem in ('昨天小李在', '小李在9号', '今天小李在'):
            with self.assertRaises(ValueError):
                study.cues(dict(key='old'), stem)
        cases = list(study.transfer())
        self.assertEqual(len(cases), 48)
        for i in range(0, len(cases), 4):
            for j in [i, i+1]:
                a, stem = cases[j]
                b, other = cases[j+2]
                self.assertEqual((stem, a['values']), (other, b['values']))
                facts, query = a['question'].split('。')
                self.assertEqual(b['question'], '，'.join(facts.split('，')[::-1])+'。'+query)
                self.assertNotIn(a['values'][2], a['question'])
            c1, c2 = [study.cues(*c) for c in cases[i:i+2]]
            self.assertEqual(c1['neutral'], c2['neutral'])
            self.assertNotEqual(c1['dated'], c2['dated'])

    def test_left_pad_mask_keeps_real_eos(self):
        tokens, mask = study.batch([[2,0],[1,2,3]], 0, 'cpu')
        self.assertEqual(tokens.tolist()[0], [0,2,0])
        self.assertEqual(mask.tolist(), [[0,1,1],[1,1,1]])

    def cohort(self):
        plans, rows = [], []
        for split in ('dev', 'fresh', 'transfer'):
            for i in range(12):
                modes = ('direct','fragment') if split == 'dev' else ('forward','reverse')
                for mode in modes:
                    if mode == 'fragment' and i == 1:
                        continue
                    for key in study.short.TIMES:
                        spec = dict(split=split, frame=i//3, rotation=i%3, key=key, mode=mode,
                                    labels=[2,5,9], values=['2','5','9'])
                        plans.append((spec, study.cues(spec, '小李在'), None if split == 'transfer' else [2,0]))
                        rows.append(dict(prediction=dict(neutral=2, dated=2), tail=[]))
        return plans, rows

    def test_good_dated_answers_cannot_cover_bad_neutral_answers(self):
        plans, rows = self.cohort()
        for i in (0,4):
            rows[94+i]['prediction']['neutral'] = 5
        self.assertTrue(study.summarize(Tok(), plans, rows)['cloze_qualified'])
        rows[102]['prediction']['neutral'] = 77
        result = study.summarize(Tok(), plans, rows)
        self.assertFalse(result['cloze_qualified'])
        self.assertEqual(result['groups']['transfer_dated']['all_four'], 12)
        self.assertEqual(result['groups']['transfer_neutral']['all_four'], 9)
        self.assertEqual(result['cloze']['transfer_neutral_forward']['outside'], 1)

    def test_missing_condition_or_row_is_rejected(self):
        plans, rows = self.cohort()
        with self.assertRaises(ValueError):
            study.summarize(Tok(), plans[:-1], rows[:-1])
        del rows[3]['prediction']['dated']
        with self.assertRaises(ValueError):
            study.summarize(Tok(), plans, rows)
