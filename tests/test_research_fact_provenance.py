from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from spora.research_explicit_facts import ExplicitFact
from spora.research_learned_revision_state import LearnedRevisionState
from spora.research_revision_state import RevisionState


def learned_state(*, state_path=None):
    return LearnedRevisionState(
        RevisionState(),
        None,
        None,
        None,
        state_path=state_path,
        head_sha256='a' * 64 if state_path is not None else None,
    )


class FactProvenanceTests(unittest.TestCase):
    def test_user_statement_outranks_document_fact(self):
        learned = learned_state()
        learned.observe_fact(
            'formal',
            False,
            source_kind='user_statement',
            text='现在不是正式场合。',
        )
        learned.observe_facts(
            (ExplicitFact('formal', True, '文档说会议正式。'),),
            source_kind='document',
            source_ref='notice.md',
        )
        self.assertIs(learned.state.facts['formal'], False)
        self.assertEqual(
            [record['source_kind'] for record in learned.state.fact_records['formal']],
            ['user_statement', 'document'],
        )

    def test_tool_receipt_outranks_web_and_document(self):
        learned = learned_state()
        learned.observe_facts(
            (ExplicitFact('formal', False, '网页说会议不正式。'),),
            source_kind='web',
        )
        learned.observe_facts(
            (ExplicitFact('formal', True, '文档说会议正式。'),),
            source_kind='document',
        )
        self.assertIs(learned.state.facts['formal'], True)
        learned.observe_facts(
            (ExplicitFact('formal', False, '工具回执显示不正式。'),),
            source_kind='tool_receipt',
            source_ref='receipt:tool-1',
        )
        self.assertIs(learned.state.facts['formal'], False)
        self.assertEqual(
            learned.state.fact_records['formal'][-1]['source_ref'],
            'receipt:tool-1',
        )

    def test_equal_priority_tool_receipts_require_clarification(self):
        learned = learned_state()
        learned.observe_facts(
            (ExplicitFact('formal', True, '回执一。'),),
            source_kind='tool_receipt',
        )
        result = learned.observe_facts(
            (ExplicitFact('formal', False, '回执二。'),),
            source_kind='tool_receipt',
        )
        self.assertIn('formal', learned.state.fact_conflicts)
        self.assertEqual(result['conflicts'][0]['fact'], 'formal')
        self.assertIs(learned.state.facts['formal'], True)

    def test_facts_records_and_conflicts_survive_restart(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'learned-revision-state.json'
            learned = learned_state(state_path=path)
            learned.observe_facts(
                (ExplicitFact('formal', True, '回执一。'),),
                source_kind='tool_receipt',
                source_ref='receipt:a',
            )
            learned.observe_facts(
                (ExplicitFact('formal', False, '回执二。'),),
                source_kind='tool_receipt',
                source_ref='receipt:b',
            )
            restored = learned_state(state_path=path)
            self.assertIn('formal', restored.state.fact_conflicts)
            self.assertEqual(restored.state.facts, learned.state.facts)
            self.assertEqual(restored.state.fact_records, learned.state.fact_records)
            self.assertEqual(restored.state.fact_conflicts, learned.state.fact_conflicts)


if __name__ == '__main__':
    unittest.main()
