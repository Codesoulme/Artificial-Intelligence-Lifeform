"""Permanently close a persisted witness turn left open by a hard interruption."""
import argparse
import json
from pathlib import Path
import sys

from spora.trace_witness import SubprocessWitness, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--private-key', type=Path, required=True)
    parser.add_argument('--public-key', type=Path, required=True)
    parser.add_argument('--reason', required=True)
    args = parser.parse_args()
    if not args.reason.strip():
        parser.error('--reason must be non-empty')
    command = [
        sys.executable,
        str(Path(__file__).resolve().with_name('spora_trace_witness_authority.py')),
        '--state', str(args.state), '--private-key', str(args.private_key),
        '--public-key', str(args.public_key),
    ]
    witness = SubprocessWitness(command)
    try:
        receipt, _ = witness.recover(reason_sha256=digest(args.reason.encode('utf-8')))
        print(json.dumps({'receipt': receipt, 'fingerprint': witness.fingerprint}, ensure_ascii=False))
    finally:
        witness.close()


if __name__ == '__main__':
    main()
