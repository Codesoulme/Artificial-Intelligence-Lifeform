"""Capture local tool results and route them through signed memory candidates."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

from .research_explicit_facts import (
    parse_explicit_facts_with_source,
    validate_fact_evidence,
)
from .research_source_receipt import create_ed25519_receipt


@dataclass(frozen=True)
class ToolExecutionResult:
    command: tuple[str, ...]
    cwd: str | None
    exit_code: int
    stdout: str
    stderr: str
    started_at_utc: str
    finished_at_utc: str
    timed_out: bool = False
    cancelled: bool = False


def execute_tool(command, *, cwd=None, timeout=30, env=None, cancel_event=None):
    if not command or not all(isinstance(part, str) for part in command):
        raise ValueError('Tool command must be a nonempty string list')
    if not 0 < timeout <= 600:
        raise ValueError('Tool timeout must be between 1 and 600 seconds')
    started = datetime.now(timezone.utc).isoformat()
    run_env = os.environ.copy()
    run_env['PYTHONIOENCODING'] = 'utf-8'
    if env is not None:
        run_env.update(env)
    process = subprocess.Popen(
        list(command),
        cwd=Path(cwd) if cwd is not None else None,
        env=run_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding='utf-8',
        errors='replace',
    )
    deadline = time.monotonic() + timeout
    timed_out = cancelled = False
    while process.poll() is None:
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            process.terminate()
            break
        if time.monotonic() >= deadline:
            timed_out = True
            process.terminate()
            break
        time.sleep(.05)
    if cancelled or timed_out:
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
    stdout, stderr = process.communicate()
    return ToolExecutionResult(
        command=tuple(command),
        cwd=str(Path(cwd).resolve()) if cwd is not None else None,
        exit_code=process.returncode if not (cancelled or timed_out) else -1,
        stdout=stdout or '',
        stderr=stderr or '',
        started_at_utc=started,
        finished_at_utc=datetime.now(timezone.utc).isoformat(),
        timed_out=timed_out,
        cancelled=cancelled,
    )


def memory_text_from_tool(result):
    if not isinstance(result, ToolExecutionResult):
        raise ValueError('A ToolExecutionResult is required')
    text = result.stdout.strip()
    if not text:
        return ''
    envelope = {
        'tool': result.command[0],
        'exit_code': result.exit_code,
        'timed_out': result.timed_out,
        'cancelled': result.cancelled,
        'output': text,
    }
    return json.dumps(envelope, ensure_ascii=False, sort_keys=True)


class ToolMemoryProxy:
    def __init__(self, *, signer_id, private_key, registry):
        if not isinstance(signer_id, str) or not signer_id:
            raise ValueError('Tool signer id is required')
        self.signer_id = signer_id
        self.private_key = private_key
        self.registry = registry

    def ingest(self, learned, text, *, receipt_id=None, facts=None):
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Tool memory text is required')
        if facts is not None:
            explicit_facts = tuple(facts)
            explicit_facts = validate_fact_evidence(explicit_facts, text)
        else:
            explicit_facts, _ = parse_explicit_facts_with_source(text)
        if explicit_facts:
            if not hasattr(learned, 'observe_facts'):
                raise ValueError('Tool facts require an explicit fact ledger')
        before = {candidate['id'] for candidate in learned.state.pending}
        receipt = create_ed25519_receipt(
            text,
            source_kind='tool_receipt',
            private_key=self.private_key,
            signer_id=self.signer_id,
            receipt_id=receipt_id,
        )
        if not self.registry.verify(receipt, text, expected_source_kind='tool_receipt'):
            raise ValueError('Tool signer is not trusted by the registry')
        if hasattr(learned, 'observe_external_bundle'):
            bundle = learned.observe_external_bundle(
                text,
                source_kind='tool_receipt',
                source_ref=f"receipt:{receipt['receipt_id']}",
                facts=explicit_facts,
                receipt=receipt,
                signer_registry=self.registry,
            )
            spans = bundle['spans'][0]
            fact_summary = bundle['facts']
            candidate_ids = [proposal['id'] for proposal in bundle['proposals']]
        else:
            spans = learned.observe_external_text(
                text,
                source_kind='tool_receipt',
                receipt=receipt,
                signer_registry=self.registry,
            )
            fact_summary = (
                learned.observe_facts(
                    explicit_facts,
                    source_kind='tool_receipt',
                    source_ref=f"receipt:{receipt['receipt_id']}",
                )
                if explicit_facts
                else {'observed': [], 'facts': {}, 'conflicts': []}
            )
            after = [
                candidate for candidate in learned.state.pending
                if candidate['id'] not in before
            ]
            candidate_ids = [candidate['id'] for candidate in after]
        return {
            'receipt': receipt,
            'spans': len(spans),
            'candidate_ids': candidate_ids,
            'facts': fact_summary,
        }

    def ingest_execution(self, learned, result):
        text = memory_text_from_tool(result)
        if not text:
            raise ValueError('Tool produced no stdout for memory ingestion')
        return self.ingest(learned, text)
