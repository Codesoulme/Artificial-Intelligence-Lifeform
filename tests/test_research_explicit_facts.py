import json
import unittest

from spora.research_explicit_facts import (
    ExplicitFact,
    extract_embedded_fact_payload,
    parse_explicit_facts_from_json_text,
    parse_fact_payload,
    validate_fact_evidence,
)


def payload(*, fact='formal', value=True, evidence='会议要求正式着装。'):
    return {
        'format': 'spora-explicit-facts-v1',
        'facts': [{
            'fact': fact,
            'value': value,
            'evidence': evidence,
        }],
    }


class ExplicitFactTests(unittest.TestCase):
    def test_strict_payload_parses_scalar_fact(self):
        facts = parse_fact_payload(payload())
        self.assertEqual(
            facts,
            (ExplicitFact('formal', True, '会议要求正式着装。'),),
        )

    def test_payload_rejects_unknown_duplicate_and_missing_evidence(self):
        invalid = payload()
        invalid['extra'] = True
        with self.assertRaises(ValueError):
            parse_fact_payload(invalid)

        duplicate = payload()
        duplicate['facts'].append(dict(duplicate['facts'][0]))
        with self.assertRaises(ValueError):
            parse_fact_payload(duplicate)

        missing = payload()
        missing['facts'][0]['evidence'] = ''
        with self.assertRaises(ValueError):
            parse_fact_payload(missing)

        invalid_name = payload(fact=' formal')
        with self.assertRaises(ValueError):
            parse_fact_payload(invalid_name)

    def test_embedded_fact_block_is_removed_from_visible_text(self):
        source = (
            '```spora-facts\n'
            + json.dumps(payload(), ensure_ascii=False)
            + '\n```\n会议通知正文。'
        )
        embedded, visible = extract_embedded_fact_payload(source)
        self.assertEqual(embedded, payload())
        self.assertEqual(visible, '会议通知正文。')

    def test_multiple_embedded_blocks_are_rejected(self):
        block = '<!-- spora-facts: ' + json.dumps(payload()) + ' -->'
        with self.assertRaises(ValueError):
            extract_embedded_fact_payload(block + '\n' + block)

    def test_evidence_must_occur_in_source(self):
        fact = ExplicitFact('formal', True, '会议要求正式着装。')
        self.assertEqual(
            validate_fact_evidence((fact,), '通知：会议要求正式着装。'),
            (fact,),
        )
        with self.assertRaises(ValueError):
            validate_fact_evidence((fact,), '通知没有相应证据。')

    def test_nested_tool_output_json_can_declare_facts(self):
        envelope = {
            'exit_code': 0,
            'output': json.dumps(payload(), ensure_ascii=False),
        }
        facts = parse_explicit_facts_from_json_text(
            json.dumps(envelope, ensure_ascii=False)
        )
        self.assertEqual(facts, (ExplicitFact('formal', True, '会议要求正式着装。'),))

    def test_nested_tool_output_uses_decoded_text_for_multiline_evidence(self):
        nested = {
            'format': 'spora-explicit-facts-v1',
            'facts': [{
                'fact': 'formal',
                'value': True,
                'evidence': '会议通知。\n请着正式装。',
            }],
        }
        envelope = {
            'exit_code': 0,
            'output': json.dumps(nested, ensure_ascii=False),
        }
        from spora.research_explicit_facts import parse_explicit_facts_with_source

        facts, source = parse_explicit_facts_with_source(
            json.dumps(envelope, ensure_ascii=False)
        )
        self.assertEqual(
            facts,
            (ExplicitFact('formal', True, '会议通知。\n请着正式装。'),),
        )
        self.assertEqual(json.loads(source), nested)


if __name__ == '__main__':
    unittest.main()
