"""Audit versioned threshold root policy rotation and registry authorization."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from spora.research_root_trust import create_root_policy, verify_root_policy
from spora.research_signer_registry import (
    SignerRegistry, verify_registry_manifest_with_policy,
)
from spora.research_source_receipt import (
    load_or_create_ed25519_keypair, public_key_fingerprint,
)


def main(args):
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    old_a_private, old_a_public = load_or_create_ed25519_keypair(
        args.output / 'old-a-private.pem', args.output / 'old-a-public.pem',
    )
    old_b_private, old_b_public = load_or_create_ed25519_keypair(
        args.output / 'old-b-private.pem', args.output / 'old-b-public.pem',
    )
    new_a_private, new_a_public = load_or_create_ed25519_keypair(
        args.output / 'new-a-private.pem', args.output / 'new-a-public.pem',
    )
    new_b_private, new_b_public = load_or_create_ed25519_keypair(
        args.output / 'new-b-private.pem', args.output / 'new-b-public.pem',
    )
    not_before = '2026-12-01T00:00:00+00:00'
    expires = '2027-12-01T00:00:00+00:00'
    at_utc = '2026-12-12T00:00:00+00:00'
    trusted = {
        public_key_fingerprint(old_a_public),
        public_key_fingerprint(old_b_public),
    }
    previous = create_root_policy(
        version=1,
        public_keys={'old-a': old_a_public, 'old-b': old_b_public},
        threshold=2,
        signing_private_keys={'old-a': old_a_private, 'old-b': old_b_private},
        not_before_utc=not_before,
        expires_at_utc=expires,
    )
    initial_valid = verify_root_policy(
        previous, trusted_fingerprints=trusted, at_utc=at_utc,
    )
    insufficient = create_root_policy(
        version=2,
        public_keys={'new-a': new_a_public, 'new-b': new_b_public},
        threshold=2,
        signing_private_keys={'old-a': old_a_private, 'new-a': new_a_private},
        previous_policy=previous,
        not_before_utc=not_before,
        expires_at_utc=expires,
    )
    insufficient_rejected = False
    try:
        verify_root_policy(
            insufficient,
            trusted_fingerprints=trusted,
            previous_policy=previous,
            at_utc=at_utc,
        )
    except ValueError:
        insufficient_rejected = True
    current = create_root_policy(
        version=2,
        public_keys={'new-a': new_a_public, 'new-b': new_b_public},
        threshold=2,
        signing_private_keys={
            'old-a': old_a_private, 'old-b': old_b_private,
            'new-a': new_a_private, 'new-b': new_b_private,
        },
        previous_policy=previous,
        not_before_utc=not_before,
        expires_at_utc=expires,
    )
    rotation_valid = verify_root_policy(
        current,
        trusted_fingerprints=trusted,
        previous_policy=previous,
        at_utc=at_utc,
    )
    tampered = dict(current)
    tampered['version'] = 3
    tampered_rejected = False
    try:
        verify_root_policy(
            tampered,
            trusted_fingerprints=trusted,
            previous_policy=previous,
            at_utc=at_utc,
        )
    except ValueError:
        tampered_rejected = True

    registry = SignerRegistry(args.output / 'signers.json')
    registry.register('tool-a', new_a_public, source_kinds={'tool_receipt'})
    manifest = registry.export_manifest(
        root_private_key=new_a_private, root_signer_id='new-a',
    )
    authorized_registry = verify_registry_manifest_with_policy(
        manifest,
        root_policy=current,
        trusted_fingerprints=trusted,
        previous_policy=previous,
        at_utc=at_utc,
    )
    checks = {
        'initial_policy_valid': initial_valid,
        'insufficient_threshold_rejected': insufficient_rejected,
        'rotation_threshold_valid': rotation_valid,
        'tampered_policy_rejected': tampered_rejected,
        'registry_authorized_by_root_policy': 'tool-a' in authorized_registry['signers'],
        'root_history_linked': current['previous_sha256'] is not None,
    }
    report = {
        'checks': checks,
        'root_policy': current,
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
