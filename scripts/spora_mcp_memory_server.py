"""Serve signed SPORA tool-memory candidates over stdio MCP."""

import argparse
from pathlib import Path
import sys

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from scripts.audit_spora_layer24_opening_window import (
    MODEL, AutoTokenizer, load_full_streamed, load_integrated_runtime,
)
from spora.research_learned_revision_state import LearnedRevisionState
from spora.research_mcp_memory_server import McpMemoryServer
from spora.research_signer_registry import SignerRegistry
from spora.research_tool_memory import ToolMemoryProxy


def main(args):
    args.profile.mkdir(parents=True, exist_ok=True)
    private_key = serialization.load_pem_private_key(
        args.private_key.read_bytes(),
        password=None,
    )
    if not isinstance(private_key, Ed25519PrivateKey):
        raise ValueError('Tool signing key must be Ed25519')
    registry = SignerRegistry(args.registry)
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
    McpMemoryServer(
        learned=learned,
        proxy=proxy,
        state_path=args.profile / 'learned-revision-state.json',
    ).serve_lines(sys.stdin, sys.stdout)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--head', type=Path, required=True)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--registry', type=Path, required=True)
    parser.add_argument('--private-key', type=Path, required=True)
    parser.add_argument('--signer-id', required=True)
    main(parser.parse_args())
