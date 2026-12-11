"""Minimal stdio MCP server for signed tool-result memory candidates."""

import json

from .research_tool_memory import execute_tool


PROTOCOL_VERSION = '2025-06-18'
TOOL_NAME = 'run_command_and_queue_memory'


class McpMemoryServer:
    def __init__(self, *, learned, proxy, execute=execute_tool):
        self.learned = learned
        self.proxy = proxy
        self.execute = execute

    @property
    def tool_definition(self):
        return {
            'name': TOOL_NAME,
            'description': (
                'Run a local command without a shell, sign its stdout, '
                'and place extracted facts in the SPORA confirmation queue.'
            ),
            'inputSchema': {
                'type': 'object',
                'properties': {
                    'command': {
                        'type': 'array',
                        'items': {'type': 'string'},
                        'minItems': 1,
                    },
                    'cwd': {'type': 'string'},
                    'timeout': {
                        'type': 'number',
                        'minimum': 1,
                        'maximum': 600,
                        'default': 30,
                    },
                },
                'required': ['command'],
                'additionalProperties': False,
            },
        }

    def _success(self, request_id, result):
        return {'jsonrpc': '2.0', 'id': request_id, 'result': result}

    def _error(self, request_id, code, message, data=None):
        error = {'code': code, 'message': message}
        if data is not None:
            error['data'] = data
        return {'jsonrpc': '2.0', 'id': request_id, 'error': error}

    def _call_tool(self, arguments):
        if not isinstance(arguments, dict):
            raise ValueError('Tool arguments must be an object')
        command = arguments.get('command')
        if not isinstance(command, list) or not command or not all(
                isinstance(part, str) for part in command):
            raise ValueError('command must be a nonempty string array')
        cwd = arguments.get('cwd')
        if cwd is not None and not isinstance(cwd, str):
            raise ValueError('cwd must be a string')
        timeout = arguments.get('timeout', 30)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ValueError('timeout must be numeric')
        execution = self.execute(command, cwd=cwd, timeout=float(timeout))
        ingested = self.proxy.ingest_execution(self.learned, execution)
        return {
            'tool': command[0],
            'exit_code': execution.exit_code,
            'timed_out': execution.timed_out,
            'stdout_chars': len(execution.stdout),
            'stderr_chars': len(execution.stderr),
            'receipt_id': ingested['receipt']['receipt_id'],
            'spans': ingested['spans'],
            'candidate_ids': ingested['candidate_ids'],
            'pending': len(self.learned.state.pending),
        }

    def handle(self, request):
        if not isinstance(request, dict) or request.get('jsonrpc') != '2.0':
            return self._error(None, -32600, 'Invalid Request')
        request_id = request.get('id')
        method = request.get('method')
        params = request.get('params', {})
        if method == 'notifications/initialized':
            return None
        if method == 'initialize':
            requested = params.get('protocolVersion') if isinstance(params, dict) else None
            return self._success(request_id, {
                'protocolVersion': requested or PROTOCOL_VERSION,
                'capabilities': {'tools': {'listChanged': False}},
                'serverInfo': {'name': 'spora-memory-tools', 'version': '0.1.0'},
            })
        if method == 'ping':
            return self._success(request_id, {})
        if method == 'tools/list':
            return self._success(request_id, {'tools': [self.tool_definition]})
        if method == 'tools/call':
            if not isinstance(params, dict) or params.get('name') != TOOL_NAME:
                return self._error(request_id, -32602, 'Unknown tool')
            try:
                summary = self._call_tool(params.get('arguments'))
            except Exception as error:
                return self._success(request_id, {
                    'content': [{'type': 'text', 'text': str(error)}],
                    'isError': True,
                })
            return self._success(request_id, {
                'content': [{
                    'type': 'text',
                    'text': json.dumps(summary, ensure_ascii=False, sort_keys=True),
                }],
                'isError': False,
            })
        if request_id is None:
            return None
        return self._error(request_id, -32601, 'Method not found')

    def serve_lines(self, lines, output):
        for line in lines:
            if not line.strip():
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError as error:
                response = self._error(None, -32700, 'Parse error', str(error))
            else:
                response = self.handle(request)
            if response is not None:
                output.write(json.dumps(response, ensure_ascii=False) + '\n')
                output.flush()
