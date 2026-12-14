"""Keep the generation witness private key outside the model process."""
import json
import sys

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from spora.trace_witness import WitnessAuthority


def reply(payload):
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + '\n')
    sys.stdout.flush()


def main():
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
            else:
                raise ValueError('Unknown witness operation')
            reply({'ok': True, 'receipt': receipt})
        except (KeyError, TypeError, ValueError) as error:
            reply({'ok': False, 'error': str(error)})


if __name__ == '__main__':
    main()
