"""Local, isolated review of exact feedback. No signing key or training in this interface."""
import argparse
import base64
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.spora_feedback import audit, load
from spora.event_ledger import EventLedger, canonical
from spora.research_feedback_permission import fingerprint, statement
from spora.research_source_receipt import verify_receipt

FORMAT = 'spora-isolated-review-v1'
RECEIPT_FIELDS = {'format', 'source_kind', 'content_sha256', 'receipt_id', 'issued_at_utc',
                  'signer_id', 'public_key_sha256', 'signature'}


@dataclass(frozen=True)
class Heads:
    trace: str
    feedback: str
    decision: str


def _events(path):
    with EventLedger(path, sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as ledger:
        ledger.connection.execute('BEGIN')
        ledger.verify()
        return ledger.events()


class _Projection:
    def __init__(self, journal, tok, pins, public, witness_public_key=None):
        trace, self.book, self.records = load(journal, tok, trace_head=pins.trace, feedback_head=pins.feedback,
                                              witness_public_key=witness_public_key)
        if not trace or not self.book.head or trace != pins.trace or self.book.head != pins.feedback:
            raise ValueError('Missing source pins')
        events = _events(journal.with_suffix('.generation.sqlite3'))
        if events[-1]['event_hash'] != trace:
            raise ValueError('Generation changed during review')
        self.positions = {e['event_hash']: e['seq'] for e in events}
        self.public = public
        self.head = ''
        self.previous = {}
        self.seen = {}
        self.cursor = (0, 0)

    def card(self, ref, action, trace, feedback):
        book = self.book
        if ref not in book.index or trace not in self.positions or feedback not in book.index:
            raise ValueError('Unknown source or snapshot')
        target = book.index[ref]
        t, f = self.positions[trace], book.index[feedback].position
        if (t < self.cursor[0] or f < self.cursor[1] or target.position > f
                or self.positions[target.witness] > t):
            raise ValueError('Out-of-order review snapshot')
        prior = self.previous.get(target.slot)
        if action == 'withdraw':
            if not prior or prior['observation'] != ref:
                raise ValueError('Wrong withdrawal target')
        else:
            # Reconstruct currency at review time, not at the end of the journal.
            latest = max(e.position for e in book.index.values() if e.slot == target.slot and e.position <= f)
            signals = [r for r in book._runtime_index.values() if r.slot == (target.experience, target.kind)
                       and self.positions[r.observation] <= t]
            marker = max(signals, key=lambda r: r.position).observation if signals else None
            if latest != target.position or marker != target.runtime_observation:
                raise ValueError('Superseded feedback')
            if (action != ('replace' if prior else 'allow')
                    or target.position <= self.seen.get(target.slot, 0)):
                raise ValueError('Conflicting or reused permission')
        body = statement(target, target.scope, action, parent=self.head,
                         previous=prior['permission'] if prior else None)
        row = self.records[target.generation]
        note = book.notes[ref]
        return dict(format=FORMAT, trace=trace, feedback=feedback, decision=body,
                    question=row['user_input'], answer=row['answer'], observed_at=row['observed_at'],
                    text=note['text'], outcome=note['outcome'])

    def apply(self, envelope):
        if set(envelope) != {'ref', 'action', 'trace', 'feedback', 'receipt'}:
            raise ValueError('Unexpected signed fields')
        ref, action = envelope['ref'], envelope['action']
        card = self.card(ref, action, envelope['trace'], envelope['feedback'])
        receipt = envelope['receipt']
        if (not isinstance(receipt, dict) or set(receipt) != RECEIPT_FIELDS
                or not all(isinstance(value, str) for value in receipt.values())
                or not verify_receipt(receipt, canonical(card), public_key=self.public,
                                      expected_source_kind='document', expected_signer_id=FORMAT)):
            raise ValueError('Untrusted review')
        # The permission pin includes the receipt bytes. Refuse alternative encodings of a signature.
        signature = receipt['signature']
        if base64.urlsafe_b64encode(base64.urlsafe_b64decode(signature)).decode('ascii') != signature:
            raise ValueError('Noncanonical signature')
        target = self.book.index[ref]
        self.cursor = self.positions[card['trace']], self.book.index[card['feedback']].position
        self.head = fingerprint(envelope)
        if action == 'withdraw':
            del self.previous[target.slot]
        else:
            self.seen[target.slot] = target.position
            self.previous[target.slot] = dict(permission=self.head, observation=ref, scope=target.scope)

    def active(self):
        return {item['permission']: item for item in self.previous.values() if self.book.current(item['observation'])}


class Review:
    """Require caller-held heads for every read. Rebuild from the sources on every operation."""

    def __init__(self, journal, tok, public, *, witness_public_key=None):
        self.journal, self.tok, self.public = journal, tok, public
        self.witness_public_key = witness_public_key
        self.path = journal.with_suffix('.review.sqlite3')

    def _read(self, pins, retry=None):
        state = _Projection(self.journal, self.tok, pins, self.public, self.witness_public_key)
        events = _events(self.path) if self.path.exists() else []
        for i, event in enumerate(events, 1):
            parent = state.head
            state.apply(event['payload'])
            if (event['seq'] != i or event['kind'] != FORMAT or event['source'] != 'review'
                    or event['event_id'] != state.head or event['idempotency_key'] != FORMAT+':'+parent):
                raise ValueError('Broken review history')
            if i == len(events) and retry == state.head and pins.decision == parent:
                return state
        if state.head != pins.decision:
            raise ValueError('Decision head mismatch')
        return state

    def active(self, pins):
        return self._read(pins).active()

    def prepare(self, pins, ref, action):
        return self._read(pins).card(ref, action, pins.trace, pins.feedback)

    def recheck(self, pins, card, displayed_digest):
        decision = card['decision']
        fresh = self.prepare(pins, decision['evidence']['observation'], decision['action'])
        if fingerprint(fresh) != displayed_digest or canonical(fresh) != canonical(card):
            raise ValueError('Displayed content changed')
        return canonical(fresh)

    @contextmanager
    def _snapshot(self, pins, *, retry=None):
        """Serialize cooperating source writers through a read or decision commit."""
        with ExitStack() as stack:
            for suffix in ('.generation.sqlite3', '.explicit.sqlite3'):
                path = self.journal.with_suffix(suffix)
                connection = sqlite3.connect(path.resolve().as_uri()+'?mode=rw', uri=True)
                stack.callback(connection.close)
                connection.execute('BEGIN IMMEDIATE')
            yield self._read(pins, retry=retry)

    def snapshot(self, pins):
        return self._snapshot(pins)

    def accept(self, pins, envelope):
        envelope = json.loads(canonical(envelope))
        if envelope['trace'] != pins.trace or envelope['feedback'] != pins.feedback:
            raise ValueError('Signed source heads differ')
        pin = fingerprint(envelope)
        with self._snapshot(pins, retry=pin) as state:
            if state.head == pin:
                return pin, True
            state.apply(envelope)
            opener = EventLedger.open if self.path.exists() else EventLedger.create
            with opener(self.path) as ledger:
                result = ledger.append(FORMAT, envelope, event_id=pin, source='review',
                                       idempotency_key=FORMAT+':'+pins.decision)
                if result['duplicate']:
                    raise ValueError('Competing review')
            return pin, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('journal', type=Path)
    parser.add_argument('ref', help='Exact feedback event hash')
    parser.add_argument('action', choices=('allow', 'replace', 'withdraw'))
    parser.add_argument('--trace-head', required=True)
    parser.add_argument('--feedback-head', required=True)
    parser.add_argument('--decision-head', required=True, help='Independently retained head, or new for no history')
    parser.add_argument('--public-key', required=True, help='Independent Ed25519 verification key, hex')
    parser.add_argument('--witness-public-key', type=Path, help='Trusted generation witness public record')
    args = parser.parse_args()
    pins = Heads(args.trace_head, args.feedback_head, '' if args.decision_head == 'new' else args.decision_head)
    try:
        public = audit.Ed25519PublicKey.from_public_bytes(bytes.fromhex(args.public_key))
        service = Review(args.journal, audit.tokenizer(), public, witness_public_key=args.witness_public_key)
        card = service.prepare(pins, args.ref, args.action)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(unsigned_review=card, sha256=fingerprint(card)), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
