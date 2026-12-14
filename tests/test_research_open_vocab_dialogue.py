import unittest
from types import SimpleNamespace
from unittest.mock import patch

from spora.identity_fingerprints import IdentityFingerprints
from spora.research_open_vocab_dialogue import (
    committed_versions, locate, pending_lookup, reference, resolve_event, resolve_pending,
)


class OpenVocabularyDialogueTests(unittest.TestCase):
    def setUp(self):
        self.identity = IdentityFingerprints(8)
        self.identity.bind(3, '许桐青')
        self.identity.bind(5, '房凌秋')
        self.fields = {3: 'drink', 5: 'work'}

    def test_direct_address_and_full_name_boundary(self):
        found = locate('最后一次更正前，许桐青的饮品是什么？', self.fields, self.identity)
        self.assertEqual(found, (3, 'registered_field'))
        for question in ('王许桐青的饮品是什么？', '许桐青岩的饮品是什么？',
                         '翻译「许桐青的饮品是什么？」', '许桐青的岗位是什么？',
                         '许桐青和房凌秋的饮品是什么？'):
            self.assertIsNone(locate(question, self.fields, self.identity)[0], question)

    def test_one_named_person_can_own_two_memory_slots(self):
        fields = {**self.fields, 6: 'work'}
        addresses = {(3, 'drink'): 3, (3, 'work'): 6, (5, 'work'): 5}
        for field, key in (('饮品', 3), ('岗位', 6)):
            actual, _ = locate(f'许桐青的{field}目前是什么？', fields, self.identity, field_addresses=addresses)
            self.assertEqual(actual, key)

    def test_history_anchors_and_fallback_have_different_admission(self):
        versions = (0, 24, 69)
        for question, expected in (('第二次更正前，许桐青的饮品叫什么？', 24),
                                   ('第二次更正后，许桐青的饮品叫什么？', 69),
                                   ('最后一次更正前，许桐青的饮品叫什么？', 24)):
            request, _ = reference(question)
            self.assertEqual(resolve_event(request, versions), (True, expected))
        request, _ = reference('许桐青的饮品上回换掉的是哪款？', 'before_latest', .9)
        self.assertEqual(resolve_event(request, versions), (True, 24))
        for question in ('许桐青的饮品叫什么？', '许桐青的首版还是当前饮品叫什么？',
                         '第二次更正前后，许桐青的饮品是什么？'):
            self.assertIsNone(reference(question, 'before_latest', .99)[0])
        for form in ('第十七版', '第１７个版本', '第17份'):
            request, _ = reference(f'许桐青的饮品{form}叫什么？')
            self.assertEqual(resolve_event(request, list(range(20))), (True, 16))
        self.assertIsNone(reference('许桐青的饮品当前第十七版叫什么？')[0])

    def test_consecutive_repeats_are_skipped_but_reversions_are_retained(self):
        memory = SimpleNamespace(owners=[3, 5, 3, 3, 3])
        with patch('spora.research_open_vocab_dialogue.read_tokens', side_effect=[(8,), (8,), (9,), (8,)]):
            self.assertEqual(committed_versions(memory, None, 3), [0, 3, 4])
        with patch('spora.research_open_vocab_dialogue.read_tokens', side_effect=[(8,), None]):
            self.assertIsNone(committed_versions(memory, None, 3))

    def test_clarification_only_accepts_offered_versions_on_same_state(self):
        versions = (0, 24, 69)
        pending = pending_lookup(3, '许桐青的饮品按首版还是当前版？', versions)
        self.assertIn('最初登记版', pending.clarification)
        self.assertNotIn('现用前一版', pending.clarification)
        self.assertEqual(resolve_pending(pending, '首版', versions), ('read', True, 0))
        self.assertEqual(resolve_pending(pending, '现用版', versions), ('read', True, None))
        self.assertFalse(resolve_pending(pending, '上一版', versions)[1])
        self.assertFalse(resolve_pending(pending, '首版', (*versions, 70))[1])
        self.assertEqual(resolve_pending(pending, '先不查了', versions)[0], 'defer')
        self.assertIsNone(pending_lookup(3, '许桐青的饮品偏酸会影响睡眠吗？', versions))
        spoken = pending_lookup(3, '许桐青的饮品上回改口时换掉的是哪项？', versions)
        self.assertEqual(resolve_pending(spoken, '上一版', versions), ('read', True, 24))
