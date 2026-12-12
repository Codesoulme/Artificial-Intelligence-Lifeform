import unittest

from scripts.rescore_spora_chat_heldout import rescore


class RescoreChatHeldoutTests(unittest.TestCase):
    def test_rescore_uses_question_mapping(self):
        result = {
            'summary': {'checked_turns': 99, 'checked_passed': 99},
            'rollouts': {
                'case': [
                    {
                        'question': '删除哪个文件？',
                        'answer': '请说明文件名。',
                        'eos': True,
                        'required': [],
                        'forbidden': [],
                        'passed': False,
                    }
                ]
            },
        }
        data = {
            'scenarios': [
                {
                    'name': 'case',
                    'turns': [
                        {
                            'question': '删除哪个文件？',
                            'required': ['文件名'],
                            'forbidden': ['为什么'],
                        }
                    ],
                }
            ]
        }
        output = rescore(result, data)
        self.assertEqual(output['summary']['checked_turns'], 1)
        self.assertEqual(output['summary']['checked_passed'], 1)
        self.assertTrue(output['rollouts']['case'][0]['passed'])


if __name__ == '__main__':
    unittest.main()
