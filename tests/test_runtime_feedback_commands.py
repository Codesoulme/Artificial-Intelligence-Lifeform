import unittest

from scripts.deepseek_spora_runtime_chat import SporaChat
from scripts.spora_qwen_chat import QwenSPORAChat


class Store:
    def __init__(self):
        self.call = None

    def record_outcome(self, experience_id, outcome, **kwargs):
        self.call = (experience_id, outcome, kwargs)
        return {
            'kind': 'value_outcome',
            'experience_id': experience_id,
            'outcome': outcome,
            **kwargs,
        }


class RuntimeFeedbackCommandTests(unittest.TestCase):
    def test_deepseek_records_outcome_for_last_experience(self):
        chat = object.__new__(SporaChat)
        chat.value_store = Store()
        chat.last_value_experience_id = 'e1'
        result = chat.record_last_outcome(
            'success',
            text='完成',
            source='user',
            score=0.8,
        )
        self.assertEqual(result['experience_id'], 'e1')
        self.assertEqual(
            chat.value_store.call,
            ('e1', 'success', {
                'text': '完成',
                'source': 'user',
                'score': 0.8,
            }),
        )

    def test_qwen_rejects_outcome_without_previous_experience(self):
        chat = object.__new__(QwenSPORAChat)
        chat.value_store = Store()
        chat.last_value_experience_id = None
        with self.assertRaises(ValueError):
            chat.record_last_outcome('failure', source='user')


if __name__ == '__main__':
    unittest.main()
