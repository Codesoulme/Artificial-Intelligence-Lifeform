import unittest

from spora.state_template_router import LABELS, state_template_label


class StateTemplateRouterTests(unittest.TestCase):
    def test_labels_are_question_driven_and_general_question_abstains(self):
        examples = {
            '蓝伞现在在哪里？': 'location_current',
            '如果那里没有，回哪里找？': 'location_origin',
            '现在谁负责什么？': 'role_summary',
            '最终买什么和数量？': 'purchase_final',
        }
        self.assertEqual(set(examples.values()), set(LABELS))
        for question, expected in examples.items():
            with self.subTest(question=question):
                self.assertEqual(state_template_label(question), expected)
        self.assertIsNone(state_template_label('请解释彩虹。'))


if __name__ == '__main__':
    unittest.main()
