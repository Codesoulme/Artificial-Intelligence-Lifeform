import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts.deepseek_spora_runtime_chat import SporaChat
from scripts.run_spora_revision_dev import SOURCE, summarize
from spora.research_structured_revision import revision_evidence, revision_position
from spora.structural_entities import KEYS, NAMES


class RevisionDevTests(unittest.TestCase):
    def test_matrix_distinct_from_registered_subjects(self):
        data = json.loads(SOURCE.read_text(encoding='utf-8'))
        self.assertTrue(set(KEYS).isdisjoint(k for k, _ in data['people']))
        self.assertTrue(set(NAMES).isdisjoint(n for _, n in data['people']))
        self.assertEqual(len({fact for h in data['histories'] for fact in h}), 12)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            summarize([], data['gates'])

    def test_versions_and_changes_are_different_coordinates(self):
        for text, expected in [('第二版', 1), ('第二次更正后', 2), ('第２次更新前', 1),
                               ('首版', 0), ('前一版', 2), ('最新', 3), ('第4版', 3)]:
            self.assertEqual(revision_position(text, 4), expected, text)

    def test_no_fallback_for_uncertainty(self):
        for text in ('第二次更正前', '第一版和第二版', '去年', '2026-01-01', '第三版',
                     '第1次更正后和首版', '翻译一下第一版', '现在和以前', '最早和目前', '第一次更正前后'):
            self.assertIsNone(revision_position(text, 2), text)
        self.assertEqual(revision_position('迁居前的住址', 2), 0)
        self.assertIsNone(revision_position('以前住哪', 3))
        self.assertIsNone(revision_position('上一版', 1))

    def setUp(self):
        self.events = [{'event': {'kind': 'structured_relation', 'entity': 8, 'identity_text': '江平',
                        'relation': 'occupation', 'fact_text': fact, 'revision_after': rev,
                        'replace_existing': rev != 5}} for rev, fact in [(5, '医生'), (12, '教师')]]
        journal = patch('spora.research_structured_revision.load_journal',
                        return_value={'digest': 'loaded', 'events': self.events})
        journal.start()
        self.addCleanup(journal.stop)
        key = (8, 'occupation')
        self.state = SimpleNamespace(relations={key: 2}, history={key: (7,)},
                                     records={7: SimpleNamespace(revision=5), 2: SimpleNamespace(revision=12)})
        self.chat = object.__new__(SporaChat)
        self.chat.state = SimpleNamespace(structured_text=self.state)
        self.chat.structural_journal_path = 'example'
        self.chat.structural_checkpoint_sha256 = 'base'
        self.chat._working_sha256 = 'loaded'
        self.chat.read_structured_relation = Mock(return_value={
            'identity_text': '江平', 'fact_text': '医生', 'slot': 7, 'revision': 5})

    def test_interleaved_global_revisions(self):
        result = revision_evidence(self.chat, '江平第一次更正前的职业是什么？')
        self.assertEqual((result['answer'], result['local_version'], result['revision']), ('医生', 1, 5))
        self.chat.read_structured_relation.assert_called_once_with(8, 'occupation', as_of_revision=5)

    def test_no_renumbering_after_history_loss(self):
        self.state.history.clear()
        self.assertIsNone(revision_evidence(self.chat, '江平第一版职业是什么？'))
        self.chat.read_structured_relation.assert_not_called()

    def test_no_arbitrary_owner_choice(self):
        self.events.append({'event': {**self.events[0]['event'], 'entity': 9, 'identity_text': '小雪'}})
        self.assertIsNone(revision_evidence(self.chat, '江平与小雪的职业是什么？'))
        self.chat.read_structured_relation.assert_not_called()

    def test_stale_or_corrupt_record_rejected(self):
        self.chat.read_structured_relation.return_value['fact_text'] = '其他'
        with self.assertRaisesRegex(ValueError, 'disagree'):
            revision_evidence(self.chat, '江平上一版的职业是什么？')
        self.chat._working_sha256 = 'stale'
        with self.assertRaisesRegex(ValueError, 'changed'):
            revision_evidence(self.chat, '江平上一版的职业是什么？')

    def test_no_legacy_fallback_or_forced_reply(self):
        self.chat.free_answer = Mock(return_value={'answer': 'unconstrained'})
        self.chat.structured_memory_answer = Mock(side_effect=AssertionError('legacy path invoked'))
        result = self.chat.free_answer_with_structured_memory('江平第七版的职业是什么？',
            revision_lookup=True, structural_evidence_copy=True)
        self.assertEqual(result['answer'], 'unconstrained')
        self.assertFalse(self.chat.free_answer.call_args.kwargs['structural_evidence_copy'])
        self.assertIsNone(result['structural_evidence'])

    def test_compact_context_uses_local_version_not_global_revision(self):
        self.chat.value_store = None
        self.chat.free_history = []
        question = '江平上一版的职业是什么？'
        self.chat.free_answer = Mock(return_value={'answer': 'original'})
        result = self.chat.free_answer_with_structured_memory(question, revision_lookup=True, compact_revision=True)
        messages = self.chat._free_messages(question, include_system=True, provenance_mode='off',
                                           structural_evidence=result['structural_evidence'])
        self.assertIn('第1版记录（过去）：医生', messages[-1]['content'])
        self.assertNotIn('第5版', messages[-1]['content'])
        self.assertEqual(result['answer'], 'original')
        with self.assertRaises(ValueError):
            self.chat.free_answer_with_structured_memory(question, compact_revision=True)

    def test_miss_is_scoped_to_known_person_and_relation_request(self):
        miss = revision_evidence(self.chat, '江平住在哪里？', include_miss=True)
        self.assertEqual(miss['reason'], 'no_unique_record')
        self.assertNotIn('fact_text', miss)
        for question in ('翻译江平的职业是什么', '翻译江平以前和现在分别做什么工作', '天气怎么样',
                         '江平的职业和住址是什么？', '其他人住在哪里？'):
            self.assertIsNone(revision_evidence(self.chat, question, include_miss=True))

    def test_inconsistent_names_under_one_key_do_not_cross_relations(self):
        self.events.append({'event': {**self.events[0]['event'], 'identity_text': '小雪', 'relation': 'age'}})
        self.assertIsNone(revision_evidence(self.chat, '小雪的职业是什么？', include_miss=True))
        self.chat.read_structured_relation.assert_not_called()
