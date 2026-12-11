import io
import json
from types import SimpleNamespace
import unittest

from spora.research_mcp_memory_server import TOOL_NAME, McpMemoryServer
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
        }


def fake_execute(command, *, cwd=None, timeout=30):
    return ToolExecutionResult(
        command=tuple(command),
        cwd=cwd,
        exit_code=0,
        stdout='赵晴负责签到。',
        stderr='',
        started_at_utc='2026-12-12T00:00:00+00:00',
        finished_at_utc='2026-12-12T00:00:01+00:00',
    )


class McpMemoryServerTests(unittest.TestCase):
    def setUp(self):
        self.learned = SimpleNamespace(state=SimpleNamespace(pending=[]))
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
        self.assertEqual(len(self.learned.state.pending), 1)

    def test_unknown_tool_is_reported_as_tool_error(self):
        response = self.server.handle({
            'jsonrpc': '2.0',
            'id': 4,
            'method': 'tools/call',
            'params': {'name': 'missing', 'arguments': {}},
        })
        self.assertEqual(response['error']['code'], -32602)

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
