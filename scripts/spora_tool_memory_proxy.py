"""Run a local command, sign its result, and queue memory candidates."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from scripts.audit_spora_layer24_opening_window import (
    MODEL, AutoTokenizer, load_full_streamed, load_integrated_runtime,
)
from spora.research_learned_revision_state import LearnedRevisionState
from spora.research_signer_registry import SignerRegistry
from spora.research_tool_memory import (
    ToolMemoryProxy, execute_tool, memory_text_from_tool,
)


def main(args):
    started = perf_counter()
    args.profile.mkdir(parents=True, exist_ok=True)
    private_key = serialization.load_pem_private_key(
        args.private_key.read_bytes(),
        password=None,
    )
    if not isinstance(private_key, Ed25519PrivateKey):
        raise ValueError('Tool signing key must be Ed25519')
    registry = SignerRegistry(args.registry)
    execution = execute_tool(
        args.command,
        cwd=args.cwd,
        timeout=args.timeout,
    )
    memory_text = memory_text_from_tool(execution)
    if not memory_text:
        raise ValueError('Tool command produced no stdout')

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    learned = LearnedRevisionState.from_files(
        args.head,
        args.result,
        runtime.decoder.base,
        tokenizer,
        state_path=args.profile / 'learned-revision-state.json',
        tensor_primary=True,
    )
    proxy = ToolMemoryProxy(
        signer_id=args.signer_id,
        private_key=private_key,
        registry=registry,
    )
    ingested = proxy.ingest(learned, memory_text)
    print(json.dumps({
        'tool': execution.command[0],
        'exit_code': execution.exit_code,
        'timed_out': execution.timed_out,
        'stdout_chars': len(execution.stdout),
        'stderr_chars': len(execution.stderr),
        'receipt_id': ingested['receipt']['receipt_id'],
        'spans': ingested['spans'],
        'candidate_ids': ingested['candidate_ids'],
        'facts': ingested['facts'],
        'ledger_event_count': learned.state.ledger_event_count,
        'ledger_segment_count': len(learned.state.ledger_segments),
        'ledger_head_hash': learned.state.ledger_head_hash,
        'pending': len(learned.state.pending),
        'seconds': perf_counter() - started,
    }, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--head', type=Path, required=True)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--registry', type=Path, required=True)
    parser.add_argument('--private-key', type=Path, required=True)
    parser.add_argument('--signer-id', required=True)
    parser.add_argument('--command-json', required=True,
                        help='JSON array containing the command and arguments')
    parser.add_argument('--cwd', type=Path)
    parser.add_argument('--timeout', type=float, default=30.)
    options = parser.parse_args()
    try:
        options.command = json.loads(options.command_json)
    except json.JSONDecodeError as error:
        parser.error(f'Invalid --command-json: {error}')
    if not isinstance(options.command, list):
        parser.error('--command-json must encode a JSON array')
    main(options)
