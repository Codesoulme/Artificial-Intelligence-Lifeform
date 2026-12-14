import json
import unittest

from scripts.deepseek_spora_joint_duconv_broad_audit import select


class JointDuconvBroadAuditTests(unittest.TestCase):
    def test_excludes_known_names_and_duplicate_texts(self):
        def row(text, knowledge):
            return json.dumps({'history': ['早上好'], 'response': text, 'knowledge': knowledge}, ensure_ascii=False)
        names = [['小明', '性别', '男'], ['小红', '性别', '女']]
        rows = [row('小明和小红都喜欢唱歌。', names), row('小明和小红都喜欢唱歌。', names),
                row('小红现在喜欢唱歌。', names), row('大家现在都喜欢唱歌。', names)]
        selected = select(rows, set(), set(), set(), count=1)
        self.assertEqual({item['group'] for item in selected}, {'single', 'multiple', 'none'})
        with self.assertRaisesRegex(ValueError, 'Insufficient'):
            select(rows, set(), set(), {'小红'}, count=1)


if __name__ == '__main__':
    unittest.main()
