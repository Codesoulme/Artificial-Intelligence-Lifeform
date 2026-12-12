"""Minimal stdio MCP server for signed tool-result memory candidates."""

import json
import threading
import time

from .research_tool_memory import execute_tool


PROTOCOL_VERSION = '2025-06-18'
TOOL_NAME = 'run_command_and_queue_memory'
RESOURCE_PENDING = 'spora://memory/pending'
RESOURCE_CURRENT = 'spora://memory/current'


class McpMemoryServer:
    def __init__(self, *, learned, proxy, execute=execute_tool, state_path=None,
                 watch_interval=1.0):
        self.learned = learned
        self.proxy = proxy
        self.execute = execute
        self.resource_subscriptions = set()
        self.state_path = state_path
        self.watch_interval = watch_interval
        self._last_revision = self._state_revision()

    def _state_revision(self):
        if self.state_path is None or not self.state_path.exists():
            return None
        try:
            payload = json.loads(self.state_path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            return None
        revision = payload.get('revision', 0)
        return revision if type(revision) is int else None

    def _notify_resources(self, output, output_lock):
        with output_lock:
            subscriptions = tuple(sorted(self.resource_subscriptions))
        for uri in subscriptions:
            self._write(output, output_lock, {
                'jsonrpc': '2.0',
                'method': 'notifications/resources/updated',
                'params': {'uri': uri},
            })

    def _watch_state(self, output, output_lock, stop_event):
        while not stop_event.wait(self.watch_interval):
            revision = self._state_revision()
            if revision is None or revision == self._last_revision:
                continue
            try:
                if hasattr(self.learned, '_write_lock'):
                    with self.learned._write_lock():
                        pass
            except Exception:
                continue
            self._last_revision = revision
            self._notify_resources(output, output_lock)

    @property
    def tool_definition(self):
        return {
            'name': TOOL_NAME,
            'description': (
                'Run a local command without a shell, sign its stdout, '
                'queue extracted spans, and record only explicit JSON facts '
                'with evidence in the SPORA source ledger.'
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

    def _pending_view(self):
        rows = []
        for candidate in self.learned.state.pending:
            receipt = candidate.get('source_receipt') or {}
            rows.append({
                'id': candidate['id'],
                'entity_kind': candidate['entity_kind'],
                'entity': candidate['entity'],
                'old_value': candidate.get('old_value'),
                'proposed_value': candidate['proposed_value'],
                'source_kind': candidate['source_kind'],
                'source_label': candidate['source_label'],
                'recorded_at_utc': candidate.get('recorded_at_utc'),
                'candidate_event_id': candidate.get('ledger_event_id'),
                'receipt_id': receipt.get('receipt_id'),
                'signer_id': receipt.get('signer_id'),
            })
        return rows

    def _current_view(self):
        state = self.learned.state
        return {
            'revision': getattr(self.learned, 'revision', None),
            'roles': dict(state.roles),
            'holders': dict(state.holders),
            'lenders': dict(state.lenders),
            'conflicts': list(state.conflicts.values()),
            'facts': dict(getattr(state, 'facts', {})),
            'fact_records': {
                fact: [dict(record) for record in records]
                for fact, records in getattr(state, 'fact_records', {}).items()
            },
            'fact_conflicts': [
                dict(conflict)
                for conflict in getattr(state, 'fact_conflicts', {}).values()
            ],
            'ledger_event_count': getattr(state, 'ledger_event_count', 0),
            'ledger_segment_count': len(getattr(state, 'ledger_segments', ())),
            'ledger_head_hash': getattr(state, 'ledger_head_hash', ''),
            'ledger_events': [
                dict(event)
                for event in getattr(state, 'ledger_events', ())[-64:]
            ],
            'pending_count': len(state.pending),
            'event_count': len(state.events),
        }

    def _call_tool(self, arguments, *, cancel_event=None, progress=None):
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
        if progress is not None:
            progress(0, 'started')
        execution = self.execute(
            command,
            cwd=cwd,
            timeout=float(timeout),
            cancel_event=cancel_event,
        )
        if execution.cancelled:
            raise RuntimeError('Tool call cancelled')
        ingested = self.proxy.ingest_execution(self.learned, execution)
        summary = {
            'tool': command[0],
            'exit_code': execution.exit_code,
            'timed_out': execution.timed_out,
            'stdout_chars': len(execution.stdout),
            'stderr_chars': len(execution.stderr),
            'receipt_id': ingested['receipt']['receipt_id'],
            'spans': ingested['spans'],
            'candidate_ids': ingested['candidate_ids'],
            'facts': ingested.get(
                'facts',
                {'observed': [], 'facts': {}, 'conflicts': []},
            ),
            'ledger_event_count': getattr(
                self.learned.state,
                'ledger_event_count',
                0,
            ),
            'ledger_segment_count': len(getattr(
                self.learned.state,
                'ledger_segments',
                (),
            )),
            'ledger_head_hash': getattr(self.learned.state, 'ledger_head_hash', ''),
            'pending': len(self.learned.state.pending),
        }
        if progress is not None:
            progress(1, 'finished')
        return summary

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
                'capabilities': {
                    'tools': {'listChanged': False},
                    'resources': {'subscribe': True, 'listChanged': False},
                    'prompts': {'listChanged': False},
                },
                'serverInfo': {'name': 'spora-memory-tools', 'version': '0.1.0'},
            })
        if method == 'ping':
            return self._success(request_id, {})
        if method == 'tools/list':
            return self._success(request_id, {'tools': [self.tool_definition]})
        if method == 'resources/list':
            return self._success(request_id, {'resources': [
                {
                    'uri': RESOURCE_PENDING,
                    'name': 'SPORA pending memory candidates',
                    'mimeType': 'application/json',
                },
                {
                    'uri': RESOURCE_CURRENT,
                    'name': 'SPORA current working memory',
                    'mimeType': 'application/json',
                },
            ]})
        if method == 'resources/read':
            if not isinstance(params, dict):
                return self._error(request_id, -32602, 'Invalid resource parameters')
            uri = params.get('uri')
            if uri == RESOURCE_PENDING:
                value = self._pending_view()
            elif uri == RESOURCE_CURRENT:
                value = self._current_view()
            else:
                return self._error(request_id, -32602, 'Unknown resource')
            return self._success(request_id, {'contents': [{
                'uri': uri,
                'mimeType': 'application/json',
                'text': json.dumps(value, ensure_ascii=False, sort_keys=True),
            }]})
        if method in {'resources/subscribe', 'resources/unsubscribe'}:
            if not isinstance(params, dict):
                return self._error(request_id, -32602, 'Invalid resource parameters')
            uri = params.get('uri')
            if uri not in {RESOURCE_PENDING, RESOURCE_CURRENT}:
                return self._error(request_id, -32602, 'Unknown resource')
            if method == 'resources/subscribe':
                self.resource_subscriptions.add(uri)
            else:
                self.resource_subscriptions.discard(uri)
            return self._success(request_id, {})
        if method == 'prompts/list':
            return self._success(request_id, {'prompts': [{
                'name': 'review_pending_memory',
                'description': 'Review pending SPORA memory candidates before confirmation.',
            }]})
        if method == 'prompts/get':
            if not isinstance(params, dict) or params.get('name') != 'review_pending_memory':
                return self._error(request_id, -32602, 'Unknown prompt')
            return self._success(request_id, {
                'description': 'Review pending SPORA memory candidates.',
                'messages': [{
                    'role': 'user',
                    'content': {
                        'type': 'text',
                        'text': (
                            'Review these pending memory candidates. Do not treat them as '
                            'confirmed facts. Also review any current fact conflicts.\n'
                            + json.dumps(
                                {
                                    'pending': self._pending_view(),
                                    'current_fact_conflicts': self._current_view()[
                                        'fact_conflicts'
                                    ],
                                },
                                ensure_ascii=False,
                                sort_keys=True,
                            )
                        ),
                    },
                }],
            })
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

    @staticmethod
    def _write(output, output_lock, response):
        if response is None:
            return
        with output_lock:
            output.write(json.dumps(response, ensure_ascii=False) + '\n')
            output.flush()

    def _run_tool_call(self, request, output, output_lock, active, cancel_event):
        request_id = request.get('id')
        params = request.get('params') or {}
        progress_token = (params.get('_meta') or {}).get('progressToken')

        def progress(value, message):
            if progress_token is None:
                return
            self._write(output, output_lock, {
                'jsonrpc': '2.0',
                'method': 'notifications/progress',
                'params': {
                    'progressToken': progress_token,
                    'progress': value,
                    'total': 1,
                    'message': message,
                },
            })

        try:
            summary = self._call_tool(
                params.get('arguments'),
                cancel_event=cancel_event,
                progress=progress,
            )
            response = self._success(request_id, {
                'content': [{
                    'type': 'text',
                    'text': json.dumps(summary, ensure_ascii=False, sort_keys=True),
                }],
                'isError': False,
            })
        except Exception as error:
            response = self._success(request_id, {
                'content': [{'type': 'text', 'text': str(error)}],
                'isError': True,
            })
        finally:
            with output_lock:
                active.pop(request_id, None)
        if 'response' in locals() and not response.get('result', {}).get('isError', True):
            self._last_revision = self._state_revision()
            self._notify_resources(output, output_lock)
        self._write(output, output_lock, response)

    def serve_lines(self, lines, output):
        output_lock = threading.Lock()
        active = {}
        threads = []
        stop_event = threading.Event()
        watcher = None
        if self.state_path is not None:
            watcher = threading.Thread(
                target=self._watch_state,
                args=(output, output_lock, stop_event),
                daemon=True,
            )
            watcher.start()
        try:
            for line in lines:
                if not line.strip():
                    continue
                try:
                    request = json.loads(line)
                except json.JSONDecodeError as error:
                    self._write(
                        output, output_lock,
                        self._error(None, -32700, 'Parse error', str(error)),
                    )
                    continue
                if request.get('method') == 'notifications/cancelled':
                    params = request.get('params') or {}
                    with output_lock:
                        cancel_event = active.get(params.get('requestId'))
                    if cancel_event is not None:
                        cancel_event.set()
                    continue
                if request.get('method') == 'tools/call' and request.get('id') is not None:
                    cancel_event = threading.Event()
                    with output_lock:
                        active[request.get('id')] = cancel_event
                    thread = threading.Thread(
                        target=self._run_tool_call,
                        args=(request, output, output_lock, active, cancel_event),
                        daemon=False,
                    )
                    threads.append(thread)
                    thread.start()
                else:
                    response = self.handle(request)
                    self._write(output, output_lock, response)
            for thread in threads:
                thread.join()
        finally:
            stop_event.set()
            if watcher is not None:
                watcher.join(timeout=max(1., self.watch_interval * 2))
