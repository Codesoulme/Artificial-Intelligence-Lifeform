import unittest

from scripts.deepseek_spora_subject_type_duie_audit import select


def row(text, subject, kind):
    return {'text': text, 'spo_list': [{'subject': subject, 'subject_type': kind}]}


class SubjectTypeDuieAuditTests(unittest.TestCase):
    def test_select_excludes_multiple_or_repeated_subjects(self):
        rows = [row('小林曾经在这里工作。', '小林', '人物'),
                row('青云公司成立于去年。', '青云公司', '企业'),
                row('小林与小林在这里工作。', '小林', '人物'),
                {'text': '小明曾加入青云公司。', 'spo_list': [
                    {'subject': '小明', 'subject_type': '人物'},
                    {'subject': '青云公司', 'subject_type': '企业'}]}]
        selected = select(rows, count=1)
        self.assertEqual({item['group'] for item in selected}, {'person', 'organization'})
        self.assertNotIn(2, [item['source_index'] for item in selected])
        self.assertNotIn(3, [item['source_index'] for item in selected])


if __name__ == '__main__':
    unittest.main()
