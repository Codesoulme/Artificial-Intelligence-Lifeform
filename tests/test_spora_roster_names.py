import unittest

from scripts import probe_spora_roster_names as probe


class Tokenizer:
    eos_token_id = 0
    alphabet = '终。？甲乙林周叶陈卫许'

    def __len__(self):
        return len(self.alphabet)

    def decode(self, tokens, **kwargs):
        return ''.join(self.alphabet[t] for t in tokens)


TOK = Tokenizer()


def fixture(decide):
    rows = []
    for key, _, answer in probe.cases():
        pick = decide(key, answer)
        logs = [[-1., -1.] if name == pick else [-2., -2.] for name in key[0]]
        rows.append(dict(logs=logs, tokens=[TOK.alphabet.index(pick), 1]))
    return rows


class RosterNameTests(unittest.TestCase):
    def test_reconstruct_truth_from_text(self):
        examples = list(probe.cases())
        self.assertEqual(len({t for _, t, _ in examples}), 256)
        self.assertEqual(len({k for k, _, _ in examples}), 256)
        for key, text, truth in examples:
            _, roster, first, second, tail = text.splitlines()
            names = roster[3:-1].split('和')
            role = tail.split('负责')[1].split('的人')[0]
            jobs = dict(line[:-1].split('负责人：') for line in (first, second))
            self.assertEqual(key[3], int(second.startswith(role)))
            self.assertEqual(set(names), set(key[0]))
            self.assertEqual(truth, {'前者': names[0], '后者': names[1]}.get(jobs[role], jobs[role]))
            self.assertEqual(jobs[next(job for job in jobs if job != role)], key[0][key[-1]])

    def test_perfect_scores(self):
        report = probe.summarize(TOK, fixture(lambda k, t: t))
        for key, row in report.items():
            self.assertEqual(row['correct'], 32)
            self.assertEqual(row['generated_correct'], 32)
            self.assertEqual(row['roster_both'], 16)
            self.assertEqual(row['unchanged'], 16 if key.endswith('direct') else 0)
            self.assertEqual(row['four_way'], 8)
            self.assertEqual(row['both_positive'], 8)
            self.assertEqual(row['target_median'], [4., 4.])
            self.assertEqual(row['nuisance_abs_median'], 0.)

    def test_fixed_word_mapping_masks_reverse_failure(self):
        report = probe.summarize(TOK, fixture(lambda k, t: k[0][k[-2]]))
        row = report['林周_relative']
        self.assertEqual(row['positive'], [8, 0])
        self.assertEqual(row['correct'], 16)
        self.assertEqual(row['unchanged'], 16)
        for metric in ('both_positive', 'four_way', 'roster_both'):
            self.assertEqual(row[metric], 0)

    def test_distractor_and_constant(self):
        report = probe.summarize(TOK, fixture(lambda k, t: k[0][k[-1]]))
        constant = probe.summarize(TOK, fixture(lambda k, t: k[0][0]))
        for name, row in report.items():
            self.assertEqual(row['distractor_flip'], 16)
            self.assertEqual(row['positive'], [0, 0])
            self.assertEqual(row['nuisance_abs_median'], 4.)
            self.assertEqual(constant[name]['distractor_flip'], 0)
            self.assertEqual(constant[name]['four_way'], 0)

    def test_ties_and_sentence_scoring(self):
        rows = fixture(lambda k, t: t)
        rows[0]['logs'] = [[-1., -6.], [-2., -1.]]
        rows[1]['logs'] = [[-2., -2.]]*2
        row = probe.summarize(TOK, rows)['甲乙_direct']
        self.assertEqual(row['correct'], 30)
        self.assertEqual(row['ties'], 1)
        self.assertEqual(row['generated_correct'], 32)

    def test_invalid_rows(self):
        rows = fixture(lambda k, t: t)
        for invalid in (rows[:-1], rows+rows[:1]):
            with self.assertRaises(ValueError):
                probe.summarize(TOK, invalid)
        for logs in ([[0., -1.]]*2, [[-1., float('nan')]]*2, [[-2.]]*2, [[-1., -1.]]):
            rows[0]['logs'] = logs
            with self.assertRaises(ValueError):
                probe.summarize(TOK, rows)

    def test_generated_classification(self):
        self.assertEqual(probe.classify(TOK, [5, 0], '林周'), '林')
        self.assertEqual(probe.classify(TOK, [5, 6, 1], '林周'), 'other')
        self.assertEqual(probe.classify(TOK, [2], '林周'), 'other')
        self.assertEqual(probe.classify(TOK, [5]*probe.base.LIMIT, '林周'), 'truncated')


if __name__ == '__main__':
    unittest.main()
