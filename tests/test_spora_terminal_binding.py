import unittest

from scripts import probe_spora_terminal_binding as probe
from scripts import probe_spora_terminal_contrast as contrast
from scripts import score_spora_terminal_binding as score


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.rows = list(probe.rows())
        self.held = self.rows[64:]

    def test_split_and_reconstruction(self):
        self.assertEqual(len(set(r['question'] for r in self.rows)), 128)
        self.assertEqual(len(score.rebuild(self.held)), 16)
        self.held[0]['own'] = 1
        with self.assertRaisesRegex(ValueError, 'labels'):
            score.rebuild(self.held)

    def test_position_does_not_resolve_target_switches(self):
        for label in ('earliest', 'latest', 'own', 'other'):
            result = probe.metrics(self.held, [r[label] for r in self.held])
            self.assertEqual(result['switch_target'], 16 if label == 'own' else 0)
            self.assertEqual(result['correct'], {'own': 64, 'other': 32}.get(label, 48))
        with self.assertRaisesRegex(ValueError, 'in-sample'):
            probe.metrics(self.rows[:64], [1]*64)

    def test_bias_and_sensitivity_are_independent(self):
        groups = score.rebuild(self.held)
        scores = [100*r['group']+r['own'] for r in self.held]
        result = score.contrast(groups, scores)
        self.assertGreater(result['between_fraction'], 0.99)
        self.assertEqual(result['own_positive'], 32)
        self.assertEqual(result['other_positive'], 0)
        self.assertEqual(result['target_over_other'], 16)
        self.assertEqual(score.contrast(groups, [0]*64)['ties'], 16)
        with self.assertRaisesRegex(ValueError, 'finite'):
            score.contrast(groups, [float('nan')]*64)

    def test_fit_only_on_training_rows_and_abstain_on_ties(self):
        vectors = probe.torch.zeros((128, 1536))
        for i, row in enumerate(self.rows):
            vectors[i, :2] = probe.torch.tensor([row['own'], row['other']])
        result = probe.evaluate(self.rows, vectors)
        self.assertEqual(result['own_probe']['correct'], 64)
        self.assertEqual(result['other_probe']['correct'], 64)
        vectors[64:, 0] = 1-vectors[64:, 0]
        self.assertEqual(probe.evaluate(self.rows, vectors)['own_probe']['correct'], 0)
        result = probe.evaluate(self.rows, vectors.zero_())
        self.assertEqual(result['own_probe']['ties'], 64)
        self.assertEqual(result['own_probe']['correct'], 0)


class ContrastTests(unittest.TestCase):
    def setUp(self):
        self.rows = list(contrast.cases(0))+list(contrast.cases(1))
        self.twins = [i ^ 3 for i in range(128)]

    def test_flip_is_local_and_reversible(self):
        for row, i in zip(self.rows, self.twins, strict=True):
            twin = contrast.flip(row['question'])
            self.assertEqual(twin, self.rows[i]['question'])
            self.assertEqual(contrast.flip(twin), row['question'])
        with self.assertRaises(ValueError):
            contrast.flip('改期结果：成功。')

    def test_relative_score_can_remove_question_offset(self):
        values = [r['own'] + 0.1*r['other'] + 10*r['group'] for r in self.rows]
        for form in contrast.measure(self.rows, self.twins, values):
            self.assertTrue(form['improved'])
            self.assertEqual(form['raw']['correct'], 32)
            self.assertEqual(form['contrast']['correct'], 64)
            self.assertEqual(form['contrast']['switch_target'], 16)

    def test_two_positions_or_constant_scores_cannot_pass(self):
        for values in ([0]*128, [r['latest'] for r in self.rows], [r['earliest'] for r in self.rows]):
            for form in contrast.measure(self.rows, self.twins, values):
                self.assertFalse(form['improved'])
                self.assertEqual(form['contrast']['switch_target'], 0)
        with self.assertRaisesRegex(ValueError, 'Wrong contrast'):
            contrast.measure(self.rows, list(range(128)), [0]*128)
