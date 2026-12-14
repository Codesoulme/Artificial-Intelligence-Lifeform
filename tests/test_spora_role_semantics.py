import unittest

from spora import research_role_semantics as study


class SemanticRoleTests(unittest.TestCase):
    def setUp(self):
        self.frame = {'item': '钥匙', 'verb': '交', 'label': 'keys'}
        self.rows = list(study.cases([self.frame], 'one'))

    def test_counterbalanced_forms_and_labels(self):
        self.assertEqual(len(self.rows), 24)
        self.assertEqual({r['form'] for r in self.rows}, set(study.FORMS))
        self.assertEqual({r['flip'] for r in self.rows}, {0, 1})
        self.assertEqual([sum(r['label'] == i for r in self.rows) for i in range(3)], [8, 8, 8])
        for form in study.FORMS:
            block = [r for r in self.rows if r['form'] == form]
            self.assertEqual(sum(r['label'] == 0 for r in block), 2)
            self.assertEqual(sum(r['label'] == 1 for r in block), 2)
            self.assertEqual(sum(r['label'] == 2 for r in block), 2)

    def test_first_name_and_question_only_are_explicit_baselines(self):
        labels = [r['label'] for r in self.rows]
        first = study.score(labels, study.first_name(self.rows), self.rows)
        question = study.score(labels, study.question_only(self.rows), self.rows)
        self.assertEqual((first['unknown_invented'], question['unknown_invented']), (0, 0))
        self.assertEqual((first['groups'], question['groups']), (0, 0))

    def test_score_does_not_treat_unknown_as_known(self):
        labels = [r['label'] for r in self.rows]
        result = study.score(labels, [2] * len(labels), self.rows)
        self.assertEqual((result['unknown_correct'], result['known_correct'],
                          result['unknown_invented']), (8, 0, 0))
        self.assertEqual(result['wrong_person'], 0)

    def test_malformed_frames_are_rejected(self):
        with self.assertRaises(ValueError):
            list(study.cases([{'item': 'x', 'verb': 'y'}], 'one'))
        with self.assertRaises(ValueError):
            list(study.cases([{'item': 1, 'verb': 'y', 'label': 'x'}], 'one'))
