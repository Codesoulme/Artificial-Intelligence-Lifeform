"""Signed, monotonic witnesses for generation boundaries.

The authority is intended to run outside the model process. It attests to the
request and the reported output digest, while the generation ledger still
stores the actual token sequence for independent replay.
"""
from dataclasses import dataclass
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat


FORMAT = 'spora-trace-witness-v1'


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')


def digest(value):
    if isinstance(value, str):
        value = value.encode('utf-8')
    return hashlib.sha256(value).hexdigest()


def _receipt_digest(receipt):
    return digest(_canonical(receipt))


def _sign(payload, key):
    signed = dict(payload, signature=base64.urlsafe_b64encode(key.sign(_canonical(payload))).decode('ascii'))
    return signed


def _verify(receipt, public_key):
    if not isinstance(receipt, dict) or receipt.get('format') != FORMAT:
        raise ValueError('Invalid witness format')
    signature = receipt.get('signature')
    if not isinstance(signature, str):
        raise ValueError('Missing witness signature')
    payload = dict(receipt)
    del payload['signature']
    try:
        public_key.verify(base64.urlsafe_b64decode(signature.encode('ascii')), _canonical(payload))
    except (InvalidSignature, ValueError, UnicodeError):
        raise ValueError('Invalid witness signature') from None


@dataclass(frozen=True)
class WitnessAuthority:
    """Issue a single append-only witness chain in an external process."""

    private_key: Ed25519PrivateKey
    next_event: int = 1
    next_turn: int = 1
    head: str | None = None
    open_turn: int | None = None
    open_start: str | None = None
    open_receipt: dict | None = None

    def _issue(self, phase, turn, fields):
        payload = dict(format=FORMAT, phase=phase, event=self.next_event, turn=turn,
                       previous=self.head, **fields)
        receipt = _sign(payload, self.private_key)
        return receipt, WitnessAuthority(self.private_key, self.next_event + 1,
                                         self.next_turn, _receipt_digest(receipt))

    def start(self, *, input_sha256, model_sha256, configuration_sha256, context_sha256,
              candidate_count, native, streamed):
        if self.open_turn is not None:
            raise ValueError('A witness turn is already open')
        if type(candidate_count) is not int or candidate_count < 1:
            raise ValueError('Candidate count must be positive')
        fields = dict(input_sha256=input_sha256, model_sha256=model_sha256,
                      configuration_sha256=configuration_sha256, context_sha256=context_sha256,
                      candidate_count=candidate_count, native=bool(native), streamed=bool(streamed))
        receipt, authority = self._issue('start', self.next_turn, fields)
        return receipt, WitnessAuthority(authority.private_key, authority.next_event,
                                         self.next_turn + 1, authority.head, self.next_turn,
                                         _receipt_digest(receipt), receipt)

    def finish(self, start_receipt, *, output_sha256, selected, candidate_count):
        if (start_receipt.get('phase') != 'start' or start_receipt.get('turn') != self.open_turn
                or _receipt_digest(start_receipt) != self.open_start):
            raise ValueError('Witness finish does not match the latest turn')
        if type(selected) is not int or not 0 <= selected < candidate_count:
            raise ValueError('Selected candidate is outside the witness range')
        receipt, authority = self._issue('finish', start_receipt['turn'], dict(
            start=_receipt_digest(start_receipt), output_sha256=output_sha256,
            selected=selected, candidate_count=candidate_count))
        return receipt, WitnessAuthority(authority.private_key, authority.next_event,
                                         authority.next_turn, authority.head, None, None)

    def abandon(self, start_receipt, *, reason_sha256):
        if (start_receipt.get('phase') != 'start' or start_receipt.get('turn') != self.open_turn
                or _receipt_digest(start_receipt) != self.open_start):
            raise ValueError('Witness abandonment does not match the latest turn')
        if not isinstance(reason_sha256, str) or len(reason_sha256) != 64:
            raise ValueError('Abandonment reason must be a SHA-256 digest')
        receipt, authority = self._issue('abandon', start_receipt['turn'], dict(
            start=_receipt_digest(start_receipt), reason_sha256=reason_sha256))
        return receipt, WitnessAuthority(authority.private_key, authority.next_event,
                                         authority.next_turn, authority.head, None, None)

    def abandon_open(self, *, reason_sha256):
        if self.open_receipt is None:
            raise ValueError('No recoverable witness turn is open')
        return self.abandon(self.open_receipt, reason_sha256=reason_sha256)


def verify_chain(receipts, public_key):
    """Verify signatures, sequence continuity, and complete start/finish pairs."""
    if not isinstance(public_key, Ed25519PublicKey):
        raise ValueError('An Ed25519 public key is required')
    if not receipts:
        raise ValueError('Witness chain is empty')
    previous = None
    starts = {}
    closed = 0
    for expected_event, receipt in enumerate(receipts, 1):
        _verify(receipt, public_key)
        if receipt.get('event') != expected_event or receipt.get('previous') != previous:
            raise ValueError('Witness event sequence is not contiguous')
        phase, turn = receipt.get('phase'), receipt.get('turn')
        if phase == 'start':
            if turn in starts:
                raise ValueError('Duplicate witness start')
            starts[turn] = receipt
        elif phase == 'finish':
            start = starts.get(turn)
            if start is None or receipt.get('start') != _receipt_digest(start):
                raise ValueError('Witness finish has no matching start')
            del starts[turn]
            closed += 1
        elif phase == 'abandon':
            start = starts.get(turn)
            if start is None or receipt.get('start') != _receipt_digest(start):
                raise ValueError('Witness abandonment has no matching start')
            if (not isinstance(receipt.get('reason_sha256'), str)
                    or len(receipt['reason_sha256']) != 64):
                raise ValueError('Invalid abandonment reason digest')
            del starts[turn]
            closed += 1
        else:
            raise ValueError('Unknown witness phase')
        previous = _receipt_digest(receipt)
    if starts:
        raise ValueError('Witness chain contains an unfinished generation')
    return dict(events=len(receipts), turns=closed, head=previous)


class SubprocessWitness:
    """Client for the private-key authority in ``scripts/``."""

    def __init__(self, command=None):
        script = Path(__file__).resolve().parents[1] / 'scripts' / 'spora_trace_witness_authority.py'
        root = script.parents[1]
        environment = os.environ.copy()
        environment['PYTHONPATH'] = str(root) + os.pathsep + environment.get('PYTHONPATH', '')
        self.process = subprocess.Popen(
            command or [sys.executable, str(script)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', bufsize=1, cwd=str(root), env=environment,
        )
        hello = self._read()
        try:
            raw = bytes.fromhex(hello['public_key'])
            self.public_key = Ed25519PublicKey.from_public_bytes(raw)
            self.public_key_hex = hello['public_key']
        except (KeyError, ValueError):
            self.close()
            raise ValueError('Witness authority did not provide a public key') from None
        self.fingerprint = digest(self.public_key.public_bytes(Encoding.Raw, PublicFormat.Raw))

    def _read(self):
        if self.process.stdout is None:
            raise ValueError('Witness authority output is unavailable')
        line = self.process.stdout.readline()
        if not line:
            error = self.process.stderr.read() if self.process.stderr is not None else ''
            raise ValueError(f'Witness authority stopped: {error.strip()}')
        response = json.loads(line)
        if response.get('ok') is False:
            raise ValueError(response.get('error', 'Witness authority request failed'))
        return response

    def _request(self, payload):
        if self.process.stdin is None or self.process.poll() is not None:
            raise ValueError('Witness authority is closed')
        self.process.stdin.write(json.dumps(payload, ensure_ascii=False) + '\n')
        self.process.stdin.flush()
        return self._read()['receipt']

    def start(self, **fields):
        return self._request(dict(op='start', **fields)), self

    def finish(self, start_receipt, **fields):
        return self._request(dict(op='finish', start_receipt=start_receipt, **fields)), self

    def abandon(self, start_receipt, **fields):
        return self._request(dict(op='abandon', start_receipt=start_receipt, **fields)), self

    def recover(self, **fields):
        return self._request(dict(op='recover', **fields)), self

    def close(self):
        if self.process.poll() is None and self.process.stdin is not None:
            try:
                self.process.stdin.write('{"op":"close"}\n')
                self.process.stdin.flush()
                self.process.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
        elif self.process.poll() is None:
            self.process.kill()
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            if stream is not None:
                stream.close()
