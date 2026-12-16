import unittest

from scripts import check_spora_confirmation_views as views
from scripts.audit_spora_confirmation_text import classify


class ConfirmationTests(unittest.TestCase):
    def test_views_and_balance(self):
        prompts, rows = views.material()
        self.assertEqual(len(prompts), 162)
        self.assertEqual(len(rows), 96)
        for i in range(0,len(rows),3):
            block = rows[i:i+3]
            self.assertEqual([r['target'] for r in block], [*block[0]['names'], '未确认'])
            self.assertEqual(len({prompts[r['inputs'][0]].split('确认单：')[0] for r in block}), 1)
            for row in block:
                self.assertEqual([len(prompts[j].splitlines()) for j in row['inputs']], [5,4,3])

    def test_strict_score_and_content(self):
        names = ['石然','朱可']
        self.assertEqual(classify('目前，未确认。', '未确认', names), 'correct')
        self.assertEqual(classify('包装负责人是李明。', '未确认', names), 'other_value')
        self.assertEqual(classify('是石然和朱可。', '未确认', names), 'both')
        self.assertEqual(classify('请确认。', '未确认', names), 'review')
        self.assertEqual(classify('引导负责人为石然。', '石然', names), 'correct')
        self.assertFalse(views.probe.score('引导负责人为石然。', False, names, '石然','石然')['exact'])
        self.assertFalse(views.probe.score('石然', True, names, '石然','石然')['exact'])
