import unittest

from spora.research_topic_scope import infer_topic_scope


class TopicScopeTests(unittest.TestCase):
    def test_explicit_topics_and_continuation(self):
        self.assertEqual(infer_topic_scope('会议请用两条要点。'), 'meeting')
        self.assertEqual(infer_topic_scope('旅行回答不超过八十个字。'), 'travel')
        self.assertEqual(infer_topic_scope('只回答两条。', 'meeting'), 'meeting')
        self.assertEqual(infer_topic_scope('换个话题。', 'travel'), 'conversation')

    def test_multiple_topic_terms_use_latest_mention(self):
        self.assertEqual(
            infer_topic_scope('会议结束后我要看去旅行的航班。'),
            'travel',
        )


if __name__ == '__main__':
    unittest.main()
