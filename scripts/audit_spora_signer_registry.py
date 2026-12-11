"""Audit trusted signer registration, rotation, revocation, and candidate writes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from spora.research_learned_revision_state import LearnedRevisionState
from spora.research_revision_spans import RevisionSpan
from spora.research_revision_state import RevisionState
from spora.research_signer_registry import SignerRegistry
from spora.research_source_receipt import (
    create_ed25519_receipt, load_or_create_ed25519_keypair,
)


def main(args):
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    first_private, first_public = load_or_create_ed25519_keypair(
        args.output / 'first-private.pem', args.output / 'first-public.pem',
    )
    second_private, second_public = load_or_create_ed25519_keypair(
        args.output / 'second-private.pem', args.output / 'second-public.pem',
    )
    unknown_private, _ = load_or_create_ed25519_keypair(
        args.output / 'unknown-private.pem', args.output / 'unknown-public.pem',
    )
    registry = SignerRegistry(args.output / 'signers.json')
    registry.register('tool-a', first_public, source_kinds={'tool_receipt'})
    text = '苏瑶负责签到。'
    first_receipt = create_ed25519_receipt(
        text, source_kind='tool_receipt',
        private_key=first_private, signer_id='tool-a',
    )
    first_valid = registry.verify(first_receipt, text, expected_source_kind='tool_receipt')
    unknown_receipt = create_ed25519_receipt(
        text, source_kind='tool_receipt',
        private_key=unknown_private, signer_id='unknown-tool',
    )
    unknown_rejected = not registry.verify(
        unknown_receipt, text, expected_source_kind='tool_receipt',
    )
    registry.rotate('tool-a', second_public, source_kinds={'tool_receipt'})
    old_rejected = not registry.verify(
        first_receipt, text, expected_source_kind='tool_receipt',
    )
    second_receipt = create_ed25519_receipt(
        text, source_kind='tool_receipt',
        private_key=second_private, signer_id='tool-a',
    )
    second_valid = registry.verify(
        second_receipt, text, expected_source_kind='tool_receipt',
    )
    learned = LearnedRevisionState(
        RevisionState(), None, None, None,
        state_path=args.output / 'state.json', head_sha256='a' * 64,
    )
    learned.observe_source(text, [
        RevisionSpan('person', 0, 2),
        RevisionSpan('trigger', 2, 4),
        RevisionSpan('task', 4, 6),
    ], source_kind='tool_receipt', receipt=second_receipt, signer_registry=registry)
    candidate_queued = (
        len(learned.state.pending) == 1
        and learned.state.pending[0]['source_receipt']['signer_id'] == 'tool-a'
    )
    root_private, root_public = load_or_create_ed25519_keypair(
        args.output / 'root-private.pem', args.output / 'root-public.pem',
    )
    _, wrong_root_public = load_or_create_ed25519_keypair(
        args.output / 'wrong-root-private.pem', args.output / 'wrong-root-public.pem',
    )
    manifest = registry.export_manifest(
        root_private_key=root_private, root_signer_id='offline-root',
    )
    installed = SignerRegistry(args.output / 'installed-signers.json')
    installed.install_manifest(manifest, root_public_key=root_public)
    manifest_installed = installed.verify(
        second_receipt, text, expected_source_kind='tool_receipt',
    )
    wrong_root_rejected = False
    try:
        SignerRegistry(args.output / 'wrong-root-signers.json').install_manifest(
            manifest, root_public_key=wrong_root_public,
        )
    except ValueError:
        wrong_root_rejected = True
    tampered_manifest = dict(manifest)
    tampered_manifest['registry_signer_count'] += 1
    tampered_manifest_rejected = False
    try:
        SignerRegistry(args.output / 'tampered-signers.json').install_manifest(
            tampered_manifest, root_public_key=root_public,
        )
    except ValueError:
        tampered_manifest_rejected = True
    registry.revoke('tool-a', reason='audit')
    revoked_rejected = not registry.verify(
        second_receipt, text, expected_source_kind='tool_receipt',
    )
    entries = registry.load()['signers']['tool-a']
    checks = {
        'registered_receipt_valid': first_valid,
        'unknown_signer_rejected': unknown_rejected,
        'rotated_old_key_rejected': old_rejected,
        'rotated_new_key_valid': second_valid,
        'candidate_queued_from_registry': candidate_queued,
        'manifest_installed': manifest_installed,
        'wrong_root_rejected': wrong_root_rejected,
        'tampered_manifest_rejected': tampered_manifest_rejected,
        'revoked_key_rejected': revoked_rejected,
        'history_preserved': [entry['status'] for entry in entries] == ['retired', 'revoked'],
    }
    report = {
        'checks': checks,
        'signer_entries': entries,
        'pending': learned.state.pending,
        'seconds': perf_counter() - started,
    }
    (args.output / 'result.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(checks, flush=True)
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    main(parser.parse_args())
