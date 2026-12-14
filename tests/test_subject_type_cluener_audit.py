import unittest

from scripts.deepseek_spora_subject_type_cluener_audit import select


class SubjectTypeCluenerAuditTests(unittest.TestCase):
    def test_only_unambiguous_valid_leading_entities_are_selected(self):
        rows = [{'text': '小李今天喜欢喝热茶。',
                 'entities': [{'start_offset': 0, 'end_offset': 2, 'entity': '小李', 'label': 'name'}]},
                {'text': '晨光公司今天推出新饮品。',
                 'entities': [{'start_offset': 0, 'end_offset': 4, 'entity': '晨光公司', 'label': 'company'}]}]
        selected = select(rows, {'name': 1, 'company': 1})
        self.assertEqual([item['label'] for item in selected], ['name', 'company'])
        rows[0]['entities'][0]['entity'] = '错误'
        with self.assertRaisesRegex(ValueError, 'annotation'):
            select(rows, {'name': 1, 'company': 1})


if __name__ == '__main__':
    unittest.main()
