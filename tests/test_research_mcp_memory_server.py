import io
import json
import threading
import time
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from spora.research_learned_revision_state import LearnedRevisionState
from spora.research_mcp_memory_server import (
    RESOURCE_CURRENT, RESOURCE_PENDING, TOOL_NAME, McpMemoryServer,
)
from spora.research_revision_spans import RevisionSpan
from spora.research_revision_state import RevisionState
from spora.research_tool_memory import ToolExecutionResult


class FakeProxy:
    def __init__(self, learned):
        self.learned = learned

    def ingest_execution(self, learned, execution):
        learned.state.pending.append({'id': 1})
        return {
            'receipt': {'receipt_id': 'receipt-1'},
            'spans': 4,
            'candidate_ids': [1],
            'facts': {
                'observed': ['formal'],
                'facts': {'formal': True},
                'conflicts': [],
            },
        }


def fake_execute(command, *, cwd=None, timeout=30, cancel_event=None):
    return ToolExecutionResult(
        command=tuple(command),
        cwd=cwd,
        exit_code=0,
        stdout='赵晴负责签到。',
        stderr='',
        started_at_utc='2026-12-12T00:00:00+00:00',
        finished_at_utc='2026-12-12T00:00:01+00:00',
    )


def cancellable_execute(command, *, cwd=None, timeout=30, cancel_event=None):
    while cancel_event is not None and not cancel_event.is_set():
        time.sleep(.01)
    return ToolExecutionResult(
        command=tuple(command),
        cwd=cwd,
        exit_code=-1,
        stdout='',
        stderr='',
        started_at_utc='2026-12-12T00:00:00+00:00',
        finished_at_utc='2026-12-12T00:00:01+00:00',
        cancelled=True,
    )


class McpMemoryServerTests(unittest.TestCase):
    def setUp(self):
        self.learned = SimpleNamespace(
            revision=2,
            state=SimpleNamespace(
                pending=[],
                roles={'签到': '赵晴'},
                holders={},
                lenders={},
                conflicts={},
                events=[{'sequence': 1}],
                facts={'formal': True},
                fact_records={
                    'formal': [{
                        'fact': 'formal',
                        'value': True,
                        'source_kind': 'tool_receipt',
                    }],
                },
                fact_conflicts={},
                ledger_events=[{
                    'event_id': 'ledger-1',
                    'kind': 'fact.recorded',
                    'event_hash': 'hash-1',
                }],
                ledger_event_count=1,
                ledger_segments=[{'path': 'ledger-segments/segment.json'}],
                ledger_head_hash='hash-1',
            ),
        )
        self.server = McpMemoryServer(
            learned=self.learned,
            proxy=FakeProxy(self.learned),
            execute=fake_execute,
        )

    def test_initialize_and_tools_list(self):
        initialized = self.server.handle({
            'jsonrpc': '2.0', 'id': 1, 'method': 'initialize',
            'params': {'protocolVersion': '2025-06-18'},
        })
        self.assertEqual(initialized['result']['protocolVersion'], '2025-06-18')
        listed = self.server.handle({
            'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list',
        })
        self.assertEqual(listed['result']['tools'][0]['name'], TOOL_NAME)
        self.assertIn('resources', initialized['result']['capabilities'])
        self.assertIn('prompts', initialized['result']['capabilities'])
        self.assertTrue(initialized['result']['capabilities']['resources']['subscribe'])

    def test_tool_call_returns_signed_candidate_summary(self):
        response = self.server.handle({
            'jsonrpc': '2.0',
            'id': 3,
            'method': 'tools/call',
            'params': {
                'name': TOOL_NAME,
                'arguments': {'command': ['python', '--version'], 'timeout': 5},
            },
        })
        self.assertFalse(response['result']['isError'])
        summary = json.loads(response['result']['content'][0]['text'])
        self.assertEqual(summary['receipt_id'], 'receipt-1')
        self.assertEqual(summary['candidate_ids'], [1])
        self.assertEqual(summary['facts']['observed'], ['formal'])
        self.assertEqual(summary['ledger_event_count'], 1)
        self.assertEqual(summary['ledger_segment_count'], 1)
        self.assertEqual(summary['ledger_head_hash'], 'hash-1')
        self.assertEqual(len(self.learned.state.pending), 1)

    def test_unknown_tool_is_reported_as_tool_error(self):
        response = self.server.handle({
            'jsonrpc': '2.0',
            'id': 4,
            'method': 'tools/call',
            'params': {'name': 'missing', 'arguments': {}},
        })
        self.assertEqual(response['error']['code'], -32602)

    def test_resources_expose_pending_and_current_memory(self):
        self.learned.state.pending.append({
            'id': 8,
            'entity_kind': 'role',
            'entity': '记录时间',
            'old_value': None,
            'proposed_value': '宋禾',
            'source_kind': 'tool_receipt',
            'source_label': '工具回执',
            'source_receipt': {'receipt_id': 'r-8', 'signer_id': 'tool-a'},
            'ledger_event_id': 'candidate-event-8',
        })
        self.learned.state.fact_conflicts['formal'] = {
            'fact': 'formal',
            'candidates': [True, False],
            'question': '以之前的值还是最新值为准？',
        }
        listed = self.server.handle({
            'jsonrpc': '2.0', 'id': 6, 'method': 'resources/list',
        })
        uris = {resource['uri'] for resource in listed['result']['resources']}
        self.assertEqual(uris, {RESOURCE_PENDING, RESOURCE_CURRENT})
        pending = self.server.handle({
            'jsonrpc': '2.0', 'id': 7, 'method': 'resources/read',
            'params': {'uri': RESOURCE_PENDING},
        })
        pending_value = json.loads(pending['result']['contents'][0]['text'])
        self.assertEqual(pending_value[0]['receipt_id'], 'r-8')
        self.assertEqual(pending_value[0]['candidate_event_id'], 'candidate-event-8')
        current = self.server.handle({
            'jsonrpc': '2.0', 'id': 8, 'method': 'resources/read',
            'params': {'uri': RESOURCE_CURRENT},
        })
        current_value = json.loads(current['result']['contents'][0]['text'])
        self.assertEqual(current_value['roles'], {'签到': '赵晴'})
        self.assertEqual(current_value['facts'], {'formal': True})
        self.assertEqual(
            current_value['fact_records']['formal'][0]['source_kind'],
            'tool_receipt',
        )
        self.assertEqual(current_value['fact_conflicts'][0]['fact'], 'formal')
        self.assertEqual(current_value['ledger_event_count'], 1)
        self.assertEqual(current_value['ledger_segment_count'], 1)
        self.assertEqual(current_value['ledger_head_hash'], 'hash-1')
        self.assertEqual(current_value['pending_count'], 1)

    def test_review_prompt_is_read_only(self):
        prompt = self.server.handle({
            'jsonrpc': '2.0', 'id': 9, 'method': 'prompts/get',
            'params': {'name': 'review_pending_memory'},
        })
        text = prompt['result']['messages'][0]['content']['text']
        self.assertIn('Do not treat them as confirmed facts', text)

    def test_cancellation_notification_stops_tool_call(self):
        server = McpMemoryServer(
            learned=self.learned,
            proxy=FakeProxy(self.learned),
            execute=cancellable_execute,
        )
        lines = [
            json.dumps({
                'jsonrpc': '2.0', 'id': 10, 'method': 'tools/call',
                'params': {
                    'name': TOOL_NAME,
                    'arguments': {'command': ['slow'], 'timeout': 5},
                },
            }) + '\n',
            json.dumps({
                'jsonrpc': '2.0', 'method': 'notifications/cancelled',
                'params': {'requestId': 10, 'reason': 'test'},
            }) + '\n',
        ]
        output = io.StringIO()
        server.serve_lines(lines, output)
        response = json.loads(output.getvalue())
        self.assertTrue(response['result']['isError'])
        self.assertIn('cancelled', response['result']['content'][0]['text'])
        self.assertFalse(self.learned.state.pending)

    def test_tool_call_emits_progress_notifications(self):
        lines = [
            json.dumps({
                'jsonrpc': '2.0', 'id': 11, 'method': 'tools/call',
                'params': {
                    'name': TOOL_NAME,
                    'arguments': {'command': ['fast'], 'timeout': 5},
                    '_meta': {'progressToken': 'p-1'},
                },
            }) + '\n',
        ]
        output = io.StringIO()
        self.server.serve_lines(lines, output)
        messages = [json.loads(line) for line in output.getvalue().splitlines()]
        progress = [
            message for message in messages
            if message.get('method') == 'notifications/progress'
        ]
        self.assertEqual([item['params']['progress'] for item in progress], [0, 1])
        self.assertTrue(any(message.get('id') == 11 for message in messages))

    def test_resource_subscription_emits_updated_notification(self):
        lines = [
            json.dumps({
                'jsonrpc': '2.0', 'id': 20, 'method': 'resources/subscribe',
                'params': {'uri': RESOURCE_PENDING},
            }) + '\n',
            json.dumps({
                'jsonrpc': '2.0', 'id': 21, 'method': 'tools/call',
                'params': {
                    'name': TOOL_NAME,
                    'arguments': {'command': ['fast'], 'timeout': 5},
                },
            }) + '\n',
        ]
        output = io.StringIO()
        self.server.serve_lines(lines, output)
        messages = [json.loads(line) for line in output.getvalue().splitlines()]
        updated = [
            message for message in messages
            if message.get('method') == 'notifications/resources/updated'
        ]
        self.assertEqual(updated[0]['params']['uri'], RESOURCE_PENDING)
        self.assertTrue(any(message.get('id') == 21 for message in messages))
        unsubscribed = self.server.handle({
            'jsonrpc': '2.0', 'id': 22, 'method': 'resources/unsubscribe',
            'params': {'uri': RESOURCE_PENDING},
        })
        self.assertIn('result', unsubscribed)
        self.assertNotIn(RESOURCE_PENDING, self.server.resource_subscriptions)

    def test_external_process_revision_triggers_resource_notification(self):
        with TemporaryDirectory() as directory:
            state_path = Path(directory) / 'state.json'
            learned = LearnedRevisionState(
                RevisionState(), None, None, None,
                state_path=state_path, head_sha256='a' * 64,
            )
            learned._save()
            server = McpMemoryServer(
                learned=learned,
                proxy=FakeProxy(learned),
                execute=fake_execute,
                state_path=state_path,
                watch_interval=.05,
            )
            writer = LearnedRevisionState(
                RevisionState(), None, None, None,
                state_path=state_path, head_sha256='a' * 64,
            )
            output = io.StringIO()

            def lines():
                yield json.dumps({
                    'jsonrpc': '2.0', 'id': 30,
                    'method': 'resources/subscribe',
                    'params': {'uri': RESOURCE_CURRENT},
                }) + '\n'

                def write_external():
                    writer._apply_spans('赵晴负责签到。', [
                        RevisionSpan('person', 0, 2),
                        RevisionSpan('trigger', 2, 4),
                        RevisionSpan('task', 4, 6),
                    ])

                thread = threading.Thread(target=write_external)
                thread.start()
                for _ in range(100):
                    if 'notifications/resources/updated' in output.getvalue():
                        break
                    time.sleep(.02)
                thread.join()

            server.serve_lines(lines(), output)
            messages = [json.loads(line) for line in output.getvalue().splitlines()]
            updated = [
                message for message in messages
                if message.get('method') == 'notifications/resources/updated'
            ]
            self.assertEqual(updated[0]['params']['uri'], RESOURCE_CURRENT)
            self.assertEqual(learned.state.roles, {'签到': '赵晴'})

    def test_stdio_loop_ignores_notification_and_emits_json(self):
        lines = [
            json.dumps({
                'jsonrpc': '2.0', 'method': 'notifications/initialized',
            }) + '\n',
            json.dumps({'jsonrpc': '2.0', 'id': 5, 'method': 'ping'}) + '\n',
        ]
        output = io.StringIO()
        self.server.serve_lines(lines, output)
        response = json.loads(output.getvalue())
        self.assertEqual(response['id'], 5)
        self.assertEqual(response['result'], {})


if __name__ == '__main__':
    unittest.main()
