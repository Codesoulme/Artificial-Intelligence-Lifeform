import unittest

from scripts.audit_duie_subject_relations import audit


class DuieSubjectAuditTests(unittest.TestCase):
    def test_multiple_subjects_and_missing_surface_are_separated(self):
        rows = [{'text': '小林加入青云公司。', 'spo_list': [
            {'subject': '小林', 'subject_type': '人物', 'predicate': '任职', 'object': '青云公司'},
            {'subject': '青云公司', 'subject_type': '企业', 'predicate': '雇员', 'object': '小林'}]},
            {'text': '天气很好。', 'spo_list': [
                {'subject': '小张', 'subject_type': '人物', 'predicate': '喜好', 'object': '天气'}]}]
        counts = audit(rows)['counts']
        self.assertEqual(counts['multiple_distinct_subjects'], 1)
        self.assertEqual(counts['mixed_subject_categories'], 1)
        self.assertEqual(counts['subject_missing'], 1)
        self.assertEqual(counts['subject_once'], 2)


if __name__ == '__main__':
    unittest.main()
