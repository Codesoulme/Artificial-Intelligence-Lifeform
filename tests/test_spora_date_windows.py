import unittest

from scripts import probe_spora_date_windows as study
from scripts import audit_spora_date_interference as drift


class WindowTests(unittest.TestCase):
    def test_cross_uses_only_selected_labels_and_reproduces_diagonal(self):
        x = study.torch.eye(8).reshape(4, 2, 8)
        labels = list(study.trial.ROLES)
        seed, updated = [0, 1], [0, 1, 2, 3]
        self.assertEqual(drift.cross(x, labels, seed, seed), study.trial.classify(x, labels, seed, 2, True))
        expected = drift.cross(x, labels, updated, seed)
        labels[2:] = [(0, 1), (1, 0)]
        self.assertEqual(drift.cross(x, labels, updated, seed), expected)
        self.assertNotEqual(drift.cross(x, labels, seed, seed)[1]['center'], expected[1]['center'])

    def test_commas_and_reversed_identifiers(self):
        a = study.views.windows('查乙日的数量，只用甲日的材料。')
        self.assertEqual(a, study.views.windows('查乙日的数量只用甲日的材料。'))
        self.assertEqual(a, ['数量只用【日期】的材料', '查【日期】的数量只用日'])
        with self.assertRaises(ValueError):
            study.views.windows('甲日和甲日')

    def test_lexical_vocabulary_ignores_evaluation_text(self):
        texts = ['查甲日的访客数，按乙日底稿。', '用甲日的摘要查乙日的书。']
        matrix, terms = study.views.lexical_features(texts, [0])
        self.assertEqual(matrix.shape, (2, 2, len(terms)))
        self.assertNotIn((1, '摘要'), terms)
        self.assertIn((1, '底稿'), terms)

    def test_matched_queries_have_invariant_window_input(self):
        rows = study.fresh()
        for a, b in zip(rows[:32], rows[32:], strict=True):
            self.assertEqual(a[1], b[1].replace('，', ''))
            self.assertEqual(a[2:4], b[2:4])
            self.assertEqual(study.views.windows(a[1]), study.views.windows(b[1]))
        self.assertEqual([r[2] for r in rows[:4]], [(0, 1), (1, 0), (1, 1), (0, 0)])

    def run_audit(self, first_role, first_intent):
        rows = study.fresh()
        roles, intents = [r[2] for r in rows], [r[3] for r in rows]
        roles[0], intents[0] = first_role, first_intent
        return study.audit(study.trial.metric(rows, roles, intents))

    def test_correct_reads_and_withdrawal_without_revival(self):
        result = self.run_audit((0, 1), 0)
        self.assertEqual(result['paired']['groups'], 8)
        for key in study.FRESH:
            stats = result[key]
            self.assertEqual(stats['reads'][0], [[None], ['initial'], ['revision'], [None]])
            self.assertEqual(stats['reads'][3], [[None, 'initial'], ['initial', 'revision']])
            self.assertEqual(stats['correct'], 96)
            self.assertEqual(stats['gaps_correct'], 48)
            self.assertEqual(stats['early'], 40)
            self.assertEqual(stats['future_sensitive'], 0)

    def test_wrong_empty_is_not_success_and_conflict_is_not_empty(self):
        swapped = self.run_audit((1, 0), 0)['new_plain']
        self.assertEqual(swapped['gaps_correct'], 46)
        self.assertEqual(swapped['wrong_empty'], 2)
        conflict = self.run_audit((0, 0), 0)['new_plain']
        self.assertEqual(conflict['unresolved'], 4)
        self.assertEqual(conflict['wrong_empty'], 0)
        self.assertEqual(conflict['correct'], 92)

    def test_wrong_query_type_can_leak_late_changes(self):
        wrong = self.run_audit((1, 1), 1)['new_plain']
        self.assertEqual(wrong['future_sensitive'], 2)
        self.assertEqual(wrong['correct'], 92)
