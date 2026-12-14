import unittest
from unittest.mock import patch

from scripts.deepseek_spora_subject_type_news_replay import select_train, summarize


def example(name, label, suffix):
    return {'text': name + suffix, 'entities': [{'start_offset': 0, 'end_offset': len(name),
                                                'entity': name, 'label': label}]}


class SubjectTypeNewsReplayTests(unittest.TestCase):
    def test_validation_names_are_excluded(self):
        validation = [example('小林', 'name', '今天来到这里。')]
        training = [example('小林', 'name', '明天来到这里。'), example('阿宁', 'name', '昨天来到这里。')]
        with patch('scripts.deepseek_spora_subject_type_news_replay.COUNTS', {'name': 1}):
            selected = select_train(training, validation)
        self.assertTrue(selected[0]['text'].startswith('阿宁'))

    def test_summary_separates_types(self):
        rows = [{'text': 'a', 'label': 'name'}, {'text': 'b', 'label': 'company'}]
        result = summarize(rows, [.9, .8])
        self.assertEqual(result['person_correct'], 1)
        self.assertEqual(result['nonperson_correct'], 0)


if __name__ == '__main__':
    unittest.main()
