import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.deepseek_spora_runtime_chat import SporaChat
from scripts.run_spora_revision_pairs import CASES, SPLITS, exposures, ingest_explicit_change, lexical, probes, read
from spora.research_structured_revision import requested_positions, revision_evidence


class RevisionPairTests(unittest.TestCase):
    def test_order_and_distinctness(self):
        self.assertEqual(requested_positions('最新与第一版', 4), ((3, 0), None))
        self.assertEqual(requested_positions('第二次更正后和第一次修改前', 4), ((2, 0), None))
        self.assertEqual(requested_positions('上一版', 4), ((2,), None))
        for text, reason in [('第三版和现在', 'ambiguous'), ('上一版和第二版', 'ambiguous'),
                             ('第一版和第五版', 'version_missing'), ('首版和去年', 'undated'),
                             ('第一版和第二版和第三版', 'ambiguous'), ('过去或是现在', 'ambiguous'),
                             ('第一版和不清楚的时候', 'ambiguous'), ('请翻译上一版和现在', 'outside_scope')]:
            self.assertEqual(requested_positions(text, 3), ((), reason), text)

    def test_distinct_partitions_and_interleaving(self):
        data = read(CASES)
        sets = []
        for split in SPLITS:
            changes = list(exposures(data[split]))
            self.assertEqual(len(changes), 12)
            self.assertEqual([r[4] for r in changes], [False] * 4 + [True] * 8)
            self.assertEqual(len(set(r['question'] for r in probes(data[split]))), 20)
            sets.append({v for row in changes for v in (row[0], row[2], row[3])})
        self.assertTrue(sets[0].isdisjoint(sets[1]))

    def test_ingest_does_not_accept_wrong_owner_missing_or_duplicate(self):
        chat = Mock()
        for previous in [None, {'identity_text': 'B', 'fact_text': 'x'}, {'identity_text': 'A', 'fact_text': ' y '}]:
            chat.read_structured_relation.return_value = previous
            with self.assertRaises(ValueError):
                ingest_explicit_change(chat, 1, 'occupation', 'A', 'y', True)
        chat.observe_structured_relation.assert_not_called()

    def test_strict_ordered_score(self):
        probe = {'values': ['a', 'b'], 'other': ['c']}
        for text in ['ba', 'aab', 'acb', 'a', 'b', '']:
            self.assertFalse(lexical(probe, text)['ordered_once'])
        self.assertTrue(lexical(probe, 'a, b')['ordered_once'])

    def setUp(self):
        self.chat = object.__new__(SporaChat)
        self.chat.value_store = None
        self.chat.free_history = []
        self.chat.structural_journal_path = 'test'
        self.chat.structural_checkpoint_sha256 = 'base'
        self.chat._working_sha256 = 'digest'
        records = {i: SimpleNamespace(revision=r) for i, r in enumerate([3, 5, 8])}
        key = (5, 'residence')
        self.chat.state = SimpleNamespace(structured_text=SimpleNamespace(
            relations={key: 2}, history={key: (0, 1)}, records=records))
        self.events = [{'event': {'kind': 'structured_relation', 'entity': 5, 'relation': 'residence',
                        'identity_text': '阿宁', 'revision_after': rec.revision, 'fact_text': str(i),
                        'replace_existing': i > 0}} for i, rec in records.items()]
        journal = patch('spora.research_structured_revision.load_journal',
                        return_value={'events': self.events, 'digest': 'digest'})
        journal.start()
        self.addCleanup(journal.stop)
        def lookup(entity, relation, as_of_revision):
            index = [3, 5, 8].index(as_of_revision)
            return {'identity_text': '阿宁', 'revision': as_of_revision, 'slot': index, 'fact_text': str(index)}
        self.chat.read_structured_relation = Mock(side_effect=lookup)

    def test_alias_reverse_order_uses_two_scoped_revisions(self):
        question = '小宁目前和最早分别住哪里？'
        evidence = revision_evidence(self.chat, question, allow_pair=True)
        self.assertEqual([r['revision'] for r in evidence['records']], [8, 3])
        messages = self.chat._free_messages(question, include_system=True, provenance_mode='off',
                                            structural_evidence=evidence)
        text = messages[-1]['content']
        self.assertLess(text.index('第3版'), text.index('第1版'))
        self.assertNotIn('第2版', text)
        self.assertIsNone(revision_evidence(self.chat, question))

    def test_partial_lookup_never_injects_first_side(self):
        self.chat.free_answer = Mock(return_value={'answer': '自由回答'})
        result = self.chat.free_answer_with_structured_memory('阿宁的第一版和第六版住址分别在哪？',
                    revision_lookup=True, revision_pairs=True, structural_evidence_copy=True)
        self.chat.read_structured_relation.assert_not_called()
        self.assertFalse(self.chat.free_answer.call_args.kwargs['structural_evidence_copy'])
        self.assertIsNone(self.chat.free_answer.call_args.kwargs['structural_miss'])
        self.assertEqual(result['structural_miss']['reason'], 'version_missing')
        self.assertEqual(result['answer'], '自由回答')

    def test_mismatch_in_second_record_cannot_return_pair(self):
        self.events[-1]['event']['fact_text'] = 'invalid'
        with self.assertRaisesRegex(ValueError, 'disagree'):
            revision_evidence(self.chat, '阿宁最早与当前住在哪？', allow_pair=True)

    def test_pair_requires_opt_in(self):
        with self.assertRaises(ValueError):
            self.chat.free_answer_with_structured_memory('阿宁现在住在哪？', revision_pairs=True)
