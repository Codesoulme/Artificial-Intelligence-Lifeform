import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from spora.generative_ui_adapters import prepare_openui_host, render_for_surface
from spora.generative_ui_protocol import (
    FORMAT,
    GenerativeUIError,
    extract_generative_ui,
    find_declared_action,
    parse_generative_ui,
    presentation_for_verified_task,
)
from spora.generative_ui_terminal import render_terminal_ui
from spora.generative_ui_session import GenerativeUISession, GenerativeUISessionError
from spora.research_learned_revision_state import LearnedRevisionState
from spora.research_revision_state import RevisionState


def table_spec():
    return {
        'format': FORMAT,
        'title': '方案比较',
        'root': {
            'id': 'root',
            'type': 'col',
            'props': {'gap': 1},
            'children': [
                {
                    'id': 'table',
                    'type': 'table',
                    'props': {
                        'columns': ['方案', '耗时'],
                        'rows': [['甲', '10 分钟'], ['乙', '20 分钟']],
                    },
                },
                {
                    'id': 'continue',
                    'type': 'button',
                    'props': {'label': '继续', 'variant': 'primary'},
                    'actions': [{
                        'id': 'continue-action',
                        'kind': 'submit',
                        'label': '继续',
                        'payload': {'choice': ['continue', 'stop']},
                    }],
                },
            ],
        },
    }


class GenerativeUIProtocolTests(unittest.TestCase):
    def test_valid_tree_renders_to_terminal_and_markdown(self):
        spec = parse_generative_ui(table_spec())
        rendered = render_for_surface(spec, 'terminal')
        self.assertIn('# 方案比较', rendered)
        self.assertIn('| 方案 | 耗时 |', rendered)
        self.assertIn('| 甲 | 10 分钟 |', rendered)
        self.assertIn('[继续]', rendered)
        action = find_declared_action(spec, 'continue', 'continue-action')
        self.assertEqual(action.kind, 'submit')
        host = prepare_openui_host(spec)
        self.assertFalse(host.executable_payload)
        self.assertEqual(host.spec['format'], FORMAT)

    def test_unknown_component_duplicate_ids_and_dangerous_props_are_rejected(self):
        with self.assertRaisesRegex(GenerativeUIError, 'Unknown UI component'):
            parse_generative_ui({
                'format': FORMAT,
                'root': {'id': 'root', 'type': 'html', 'props': {}},
            })
        duplicate = table_spec()
        duplicate['root']['children'][0]['id'] = 'root'
        with self.assertRaisesRegex(GenerativeUIError, 'Duplicate node id'):
            parse_generative_ui(duplicate)
        dangerous = table_spec()
        dangerous['root']['children'][0]['props']['html'] = '<script>x</script>'
        with self.assertRaises(GenerativeUIError):
            parse_generative_ui(dangerous)

    def test_unregistered_action_and_unsafe_payload_are_rejected(self):
        action = table_spec()
        action['root']['children'][1]['actions'][0]['kind'] = 'open_url'
        with self.assertRaisesRegex(GenerativeUIError, 'not allowed'):
            parse_generative_ui(action)
        unsafe = table_spec()
        unsafe['root']['children'][1]['actions'][0]['payload']['url'] = 'https://example.test'
        with self.assertRaisesRegex(GenerativeUIError, 'not permitted'):
            parse_generative_ui(unsafe)

    def test_state_bindings_are_variable_names_and_terminal_controls_are_stripped(self):
        unsafe = table_spec()
        unsafe['root']['children'][0]['state_bindings'] = {
            'rows': 'javascript:alert(1)',
        }
        with self.assertRaisesRegex(GenerativeUIError, 'state binding'):
            parse_generative_ui(unsafe)
        spec = parse_generative_ui({
            'format': FORMAT,
            'root': {
                'id': 'root',
                'type': 'text',
                'props': {
                    'text': '\x1b[31m\u202e[链接](javascript:alert(1))\x1b[0m',
                },
            },
        })
        rendered = render_terminal_ui(spec)
        self.assertNotIn('\x1b', rendered)
        self.assertNotIn('\u202e', rendered)
        self.assertIn('\\[链接\\]\\(javascript:alert\\(1\\)\\)', rendered)

    def test_cycles_depth_and_node_count_are_bounded(self):
        cyclic = {'format': FORMAT, 'root': {'id': 'root', 'type': 'col', 'props': {}}}
        cyclic['root']['children'] = [cyclic['root']]
        with self.assertRaises(GenerativeUIError):
            parse_generative_ui(cyclic)
        chain = {
            'id': 'leaf',
            'type': 'text',
            'props': {'text': 'end'},
        }
        for index in range(18):
            chain = {
                'id': f'container-{index}',
                'type': 'col',
                'props': {},
                'children': [chain],
            }
        with self.assertRaisesRegex(GenerativeUIError, 'depth|deeply'):
            parse_generative_ui({'format': FORMAT, 'root': chain})

    def test_fenced_ui_is_extracted_and_invalid_ui_falls_back_to_text(self):
        payload = json.dumps(table_spec(), ensure_ascii=False)
        parts = extract_generative_ui(f'先看比较。\n```spora-ui\n{payload}\n```')
        self.assertEqual(parts.text, '先看比较。')
        self.assertIsNotNone(parts.spec)
        invalid = extract_generative_ui(
            '原回答\n```spora-ui\n{"format":"spora-generative-ui-v1",'
            '"root":{"id":"x","type":"script","props":{}}}\n```'
        )
        self.assertIsNone(invalid.spec)
        self.assertIn('原回答', invalid.text)
        self.assertIn('Unknown UI component', invalid.error)
        malformed = extract_generative_ui(
            '原回答\n```spora-ui\n{bad}\n```'
        )
        self.assertIsNone(malformed.spec)
        self.assertIn('not valid JSON', malformed.error)

    def test_verified_plan_gets_a_scoped_presentation_without_changing_answer(self):
        answer = '1. 明确目标。\n2. 准备材料。\n3. 检查结果。'
        spec = presentation_for_verified_task('planning', 'verified', answer)
        self.assertIsNotNone(spec)
        self.assertEqual(spec.root.children[1].props['items'], [
            '明确目标。',
            '准备材料。',
            '检查结果。',
        ])
        self.assertIsNone(
            presentation_for_verified_task('planning', 'unknown', answer)
        )

    def test_ui_events_are_declared_validated_and_restore(self):
        spec = parse_generative_ui(table_spec())
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'state.json'
            learned = LearnedRevisionState(
                RevisionState(),
                None,
                None,
                None,
                state_path=path,
                head_sha256='a' * 64,
            )
            generated = learned.record_ui_generated(
                '比较甲乙方案',
                spec,
                ui_instance_id='ui-1',
            )
            duplicate_generated = learned.record_ui_generated(
                '比较甲乙方案',
                spec,
                ui_instance_id='ui-1',
            )
            with self.assertRaisesRegex(ValueError, 'different content'):
                learned.record_ui_generated(
                    '另一个问题',
                    spec,
                    ui_instance_id='ui-1',
                )
            rendered = learned.record_ui_rendered(
                spec,
                'terminal-markdown-v1',
                ui_instance_id='ui-1',
                generated_event_id=generated['event_id'],
            )
            render_failed = learned.record_ui_render_failed(
                spec,
                'terminal-markdown-v1',
                'terminal unavailable',
                ui_instance_id='ui-1',
                generated_event_id=generated['event_id'],
            )
            with self.assertRaisesRegex(ValueError, 'does not match'):
                learned.record_ui_action(
                    spec,
                    'continue',
                    'continue-action',
                    'continue',
                    ui_instance_id='ui-other',
                    generated_event_id=generated['event_id'],
                    action_request_id='request-wrong-instance',
                )
            with self.assertRaisesRegex(ValueError, 'not allowed'):
                learned.record_ui_action(
                    spec,
                    'continue',
                    'continue-action',
                    'delete',
                    ui_instance_id='ui-1',
                    generated_event_id=generated['event_id'],
                    action_request_id='request-forbidden',
                )
            action = learned.record_ui_action(
                spec,
                'continue',
                'continue-action',
                'continue',
                ui_instance_id='ui-1',
                generated_event_id=generated['event_id'],
                action_request_id='request-1',
            )
            with self.assertRaisesRegex(ValueError, 'another action'):
                learned.record_ui_action(
                    spec,
                    'continue',
                    'continue-action',
                    'stop',
                    ui_instance_id='ui-1',
                    generated_event_id=generated['event_id'],
                    action_request_id='request-1',
                )
            failed = learned.record_ui_validation_failed(
                '生成脚本界面',
                'Unknown UI component: script',
                '```spora-ui\n{"format":"spora-generative-ui-v1"}\n```',
            )
            self.assertEqual(generated['kind'], 'ui.generated')
            self.assertTrue(duplicate_generated['duplicate'])
            self.assertEqual(rendered['kind'], 'ui.rendered')
            self.assertEqual(render_failed['kind'], 'ui.render_failed')
            self.assertEqual(action['kind'], 'ui.action')
            self.assertEqual(failed['kind'], 'ui.validation_failed')
            restored = LearnedRevisionState(
                RevisionState(),
                None,
                None,
                None,
                state_path=path,
                head_sha256='a' * 64,
            )
            self.assertEqual(
                [event['kind'] for event in restored.state.ledger_events],
                [
                    'ui.generated',
                    'ui.rendered',
                    'ui.render_failed',
                    'ui.action',
                    'ui.validation_failed',
                ],
            )
            self.assertEqual(
                restored.state.verify_event_ledger()['head_hash'],
                restored.state.ledger_head_hash,
            )

    def test_action_event_must_reference_a_declared_action(self):
        spec = parse_generative_ui(table_spec())
        learned = LearnedRevisionState(RevisionState(), None, None, None)
        generated = learned.record_ui_generated(
            '比较方案',
            spec,
            ui_instance_id='ui-1',
        )
        with self.assertRaisesRegex(ValueError, 'not declared'):
            learned.record_ui_action(
                spec,
                'continue',
                'missing',
                ui_instance_id='ui-1',
                generated_event_id=generated['event_id'],
            )

    def test_ui_session_requires_a_bound_action_before_revision(self):
        spec = parse_generative_ui(table_spec())
        next_spec = parse_generative_ui({
            'format': FORMAT,
            'root': {
                'id': 'root-next',
                'type': 'text',
                'props': {'text': '已收到选择。'},
            },
        })
        learned = LearnedRevisionState(RevisionState(), None, None, None)
        session = GenerativeUISession(learned)
        first = session.begin('选择下一步', spec, ui_instance_id='ui-first')
        with self.assertRaisesRegex(GenerativeUISessionError, 'rendered'):
            session.apply_action('continue', 'continue-action', 'continue', ui_instance_id='ui-first')
        session.render('terminal-markdown-v1')
        with self.assertRaisesRegex(GenerativeUISessionError, 'must follow'):
            session.revise('选择后的界面', next_spec)
        action = session.apply_action(
            'continue', 'continue-action', 'continue', ui_instance_id='ui-first', action_request_id='request-1',
        )
        with self.assertRaisesRegex(GenerativeUISessionError, 'already has'):
            session.apply_action('continue', 'continue-action', 'stop', ui_instance_id='ui-first')
        second = session.revise('选择后的界面', next_spec, ui_instance_id='ui-second')
        self.assertEqual(first['payload']['state_version'], 0)
        self.assertEqual(second['payload']['state_version'], 1)
        self.assertEqual(second['payload']['parent_action_event_id'], action['event_id'])
        self.assertEqual(session.model_context()['state_version'], 1)

    def test_stale_click_cannot_target_reused_button_after_revision(self):
        learned = LearnedRevisionState(RevisionState(), None, None, None)
        session = GenerativeUISession(learned)
        session.begin('第一页', table_spec(), ui_instance_id='first')
        session.render('terminal-markdown-v1')
        session.apply_action('continue', 'continue-action', 'continue', ui_instance_id='first')
        session.revise('第二页', table_spec(), ui_instance_id='second')
        with self.assertRaisesRegex(GenerativeUISessionError, 'rendered'):
            session.apply_action('continue', 'continue-action', 'continue', ui_instance_id='second')
        session.render('terminal-markdown-v1')
        head = learned.state.ledger_head_hash
        with self.assertRaisesRegex(GenerativeUISessionError, 'stale'):
            session.apply_action('continue', 'continue-action', 'continue', ui_instance_id='first')
        self.assertEqual(head, learned.state.ledger_head_hash)
        session.apply_action('continue', 'continue-action', 'continue', ui_instance_id='second')

    def test_mutated_spec_and_dangerous_action_input_cannot_cross_trust_boundaries(self):
        spec = parse_generative_ui(table_spec())
        learned = LearnedRevisionState(RevisionState(), None, None, None)
        generated = learned.record_ui_generated(
            '比较方案',
            spec,
            ui_instance_id='ui-1',
        )
        with self.assertRaises(ValueError):
            learned.record_ui_action(
                spec,
                'continue',
                'continue-action',
                {'script': 'rm -rf /'},
                ui_instance_id='ui-1',
                generated_event_id=generated['event_id'],
            )
        spec.root.props['html'] = '<script>alert(1)</script>'
        with self.assertRaises(GenerativeUIError):
            learned.record_ui_generated(
                '比较方案',
                spec,
                ui_instance_id='ui-2',
            )
        with self.assertRaises(GenerativeUIError):
            prepare_openui_host(spec)
        with self.assertRaises(GenerativeUIError):
            render_terminal_ui(spec)

    def test_deeply_nested_input_is_rejected_without_recursion_error(self):
        value = 'leaf'
        for _ in range(2_000):
            value = [value]
        with self.assertRaisesRegex(GenerativeUIError, 'nested too deeply|JSON-safe'):
            parse_generative_ui({
                'format': FORMAT,
                'root': {
                    'id': 'root',
                    'type': 'text',
                    'props': {'text': value},
                },
            })


if __name__ == '__main__':
    unittest.main()
