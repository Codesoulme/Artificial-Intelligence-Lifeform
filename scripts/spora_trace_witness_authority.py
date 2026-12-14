"""Keep the generation witness private key outside the model process."""
import json
import argparse
from pathlib import Path
import sys

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from spora.research_source_receipt import load_or_create_ed25519_keypair, public_key_fingerprint
from spora.trace_witness import WitnessAuthority


def reply(payload):
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + '\n')
    sys.stdout.flush()


def load_authority(state_path, private_path, public_path):
    private, public = load_or_create_ed25519_keypair(private_path, public_path)
    if not state_path.exists():
        return WitnessAuthority(private)
    state = json.loads(state_path.read_text(encoding='utf-8'))
    expected = public_key_fingerprint(public)
    if state.get('format') != 'spora-trace-witness-state-v1' or state.get('fingerprint') != expected:
        raise ValueError('Witness state does not match its public key')
    return WitnessAuthority(private, state['next_event'], state['next_turn'], state['head'],
                            state['open_turn'], state['open_start'], state.get('open_receipt'))


def save_authority(state_path, authority):
    payload = {
        'format': 'spora-trace-witness-state-v1',
        'fingerprint': public_key_fingerprint(authority.private_key.public_key()),
        'next_event': authority.next_event,
        'next_turn': authority.next_turn,
        'head': authority.head,
        'open_turn': authority.open_turn,
        'open_start': authority.open_start,
        'open_receipt': authority.open_receipt,
    }
    temporary = state_path.with_name(state_path.name + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(state_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--state', type=Path)
    parser.add_argument('--private-key', type=Path)
    parser.add_argument('--public-key', type=Path)
    args = parser.parse_args()
    if bool(args.state) != bool(args.private_key) or bool(args.state) != bool(args.public_key):
        parser.error('--state, --private-key and --public-key must be supplied together')
    if args.state:
        args.state.parent.mkdir(parents=True, exist_ok=True)
        authority = load_authority(args.state, args.private_key, args.public_key)
    else:
        authority = WitnessAuthority(Ed25519PrivateKey.generate())
    public = authority.private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
    reply({'ok': True, 'public_key': public})
    for line in sys.stdin:
        try:
            request = json.loads(line)
            operation = request.pop('op')
            if operation == 'close':
                return
            if operation == 'start':
                receipt, authority = authority.start(**request)
            elif operation == 'finish':
                start = request.pop('start_receipt')
                receipt, authority = authority.finish(start, **request)
            elif operation == 'abandon':
                start = request.pop('start_receipt')
                receipt, authority = authority.abandon(start, **request)
            elif operation == 'recover':
                receipt, authority = authority.abandon_open(**request)
            else:
                raise ValueError('Unknown witness operation')
            if args.state:
                save_authority(args.state, authority)
            reply({'ok': True, 'receipt': receipt})
        except (KeyError, TypeError, ValueError) as error:
            reply({'ok': False, 'error': str(error)})


if __name__ == '__main__':
    main()
