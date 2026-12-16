import unittest

from scripts import probe_spora_role_completion as probe
from scripts import replay_spora_role_completion as replay


class Tokenizer:
    eos_token_id = 0

    def __len__(self):
        return 4

    def decode(self, tokens, **kwargs):
        return ''.join('终甲乙。'[t] for t in tokens)


class RoleCompletionTests(unittest.TestCase):
    def test_truth_reconstructed_from_record(self):
        rows = list(probe.cases())
        self.assertEqual(len(set(text for _, text, _ in rows)), 40)
        for _, text, expected in rows:
            _, roster, a, b, tail = text.splitlines()
            names = roster[3:-1].split('和')
            role = tail.split('负责')[1].split('的人')[0]
            fields = dict(line[:-1].split('负责人：') for line in (a, b))
            value = fields[role]
            self.assertEqual(expected, {'前者': names[0], '后者': names[1]}.get(value, value))

    def test_pairs_require_both_answers(self):
        rows = list(probe.cases())
        perfect = probe.summarize([answer for _, _, answer in rows])
        self.assertEqual(perfect['relative']['four_way'], 4)
        self.assertEqual(perfect['unknown']['roster_pairs'], 4)
        constant = probe.summarize(['甲']*len(rows))
        self.assertEqual(constant['direct']['correct'], 8)
        self.assertEqual(constant['direct']['roster_pairs'], 4)
        self.assertEqual(constant['relative']['roster_pairs'], 0)
        self.assertEqual(constant['unknown']['named'], 8)
        self.assertEqual(constant['direct']['four_way'], 0)
        distractor = probe.summarize([key[-1] for key, _, _ in rows])
        self.assertEqual(distractor['relative']['distractor_pairs'], 0)

    def test_ambiguous_empty_and_incomplete_are_not_names(self):
        for text in ('甲或乙。', '前者。', '甲，可能是乙。', '\n', '甲乙。'):
            self.assertEqual(probe.classify(text, True), 'other')
        self.assertEqual(probe.classify('甲', False), 'truncated')
        self.assertEqual(probe.classify('未注明。', True), '未注明')

    def test_stop_and_budget(self):
        tok = Tokenizer()
        for tokens in ([1, 0], [1, 3]):
            self.assertEqual(probe.first_sentence(tok, tokens)[1], '甲')
        self.assertEqual(probe.first_sentence(tok, [1]*probe.LIMIT)[1], 'truncated')
        for invalid in ([], [1], [1, 0, 2], [1, 3, 2], [4], [-1], [True], [1]*(probe.LIMIT+1)):
            with self.assertRaises(ValueError):
                probe.first_sentence(tok, invalid)

    def test_require_exact_count_and_classes(self):
        for bad in (['甲']*39, ['乙']*41, ['invalid']*40):
            with self.assertRaises(ValueError):
                probe.summarize(bad)


class RoleScoreTests(unittest.TestCase):
    def setUp(self):
        self.suffixes = [[1, 3], [2, 3], [4, 5, 3]]
        self.sequences = [[1, 3] for _ in probe.cases()]
        self.rows = []
        for _, _, truth in probe.cases():
            logs = [[-2., -2.], [-2., -2.], [-2., -2., -2.]]
            index = replay.score.WORDS.index(truth)
            logs[index] = [-1.] * len(logs[index])
            self.rows.append(dict(logs=logs, first=[1, 1, 1]))

    def test_correct_sign_after_roster_swap_and_no_distractor_effect(self):
        result = replay.score.summarize(self.rows, self.suffixes, self.sequences)
        for mode in ('direct', 'relative'):
            group = result['summary'][mode]
            self.assertEqual(group['deltas'], [4.] * 8)
            self.assertEqual(group['nuisance'], [0.] * 8)
        self.assertEqual(result['summary']['unknown']['correct'], 8)

    def test_joint_score_overrides_first_token_and_reports_ties(self):
        self.rows[0]['logs'][:2] = [[-1., -8.], [-2., -1.]]
        self.rows[1]['logs'][:2] = [[-2., -1.], [-2., -1.]]
        result = replay.score.summarize(self.rows, self.suffixes, self.sequences)
        self.assertEqual(result['decisions'][:2], ['乙', 'other'])

    def test_corrupt_values_or_width(self):
        for bad in ([float('nan'), -1.], [-1.], [0.1, -1.], [-1., -float('inf')]):
            self.rows[0]['logs'][0] = bad
            with self.assertRaises(ValueError):
                replay.score.summarize(self.rows, self.suffixes, self.sequences)

    def test_replay_discrepancy(self):
        changed = [dict(logs=[[-2., -2.], [-1., -1.], [-2., -2., -2.]], first=[1]*3), *self.rows[1:]]
        result = replay.compare(self.rows, changed, self.suffixes, self.sequences)
        self.assertEqual(result['changes'], [0])
        changed[0]['first'][1] = 2
        with self.assertRaises(ValueError):
            replay.compare(self.rows, changed, self.suffixes, self.sequences)
