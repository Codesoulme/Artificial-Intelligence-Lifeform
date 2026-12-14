"""Local feedback addressed to witnessed generations. Recording never grants learning rights."""
from dataclasses import dataclass
from pathlib import Path
import sqlite3

from .event_ledger import EventLedger, canonical, digest
from . import research_feedback_permission as permission

KIND = 'explicit.feedback.v1'


@dataclass(frozen=True)
class Target:
    experience: str
    generation: str
    experience_digest: str
    witness: str


@dataclass(frozen=True)
class ExplicitEvidence(permission.Evidence):
    scope: str
    witness: str
    runtime_observation: str | None

    @property
    def slot(self):
        return self.experience, self.scope


def _hash(obj):
    return digest(canonical(obj).encode('utf-8'))


def _validate(note):
    if (set(note) != {'generation', 'scope', 'previous', 'action', 'text', 'outcome'}
            or note['scope'] not in permission.SCOPE or note['action'] not in ('note', 'withdraw')):
        raise ValueError('Invalid feedback request')
    text, outcome = note['text'], note['outcome']
    if note['action'] == 'withdraw':
        if not note['previous'] or text is not None or outcome is not None:
            raise ValueError('Withdrawal requires an existing note and no new content')
    elif (not isinstance(text, str) or not text.strip() or
          (outcome not in ('success', 'failure', 'mixed', 'unknown') if note['scope'] == 'outcome'
           else outcome is not None)):
        raise ValueError('Expected explicit text and a result only for outcomes')


def _key(note):
    return _hash([KIND, note['generation'], note['scope'], note['previous']])


def _read(path):
    if not path.exists():
        return [], ''
    connection = sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)
    with EventLedger(path, connection) as ledger:
        connection.execute('BEGIN')
        chain = ledger.verify()
        return ledger.events(), chain['head_hash']


class Feedback:
    """Projection over one verified conversation journal and its separate local notes."""

    def __init__(self, path, targets, runtime, *, expected_head=None):
        self.path = Path(path)
        self.targets = targets
        self._runtime_index = runtime
        self.runtime = {}
        for row in runtime.values():
            self.runtime[row.slot] = row.observation
        self._refresh(expected_head)

    def _refresh(self, expected_head=None):
        events, self.head = _read(self.path)
        if expected_head is not None and self.head != expected_head:
            raise ValueError('Feedback head mismatch')
        self.latest, self.index, self.notes, self.requests = {}, {}, {}, {}
        for i, event in enumerate(events, 1):
            self._project(event, i, self._runtime_index)

    def _project(self, event, position, runtime):
        body = event['payload']
        note, marker = body['request'], body['runtime_observation']
        _validate(note)
        target = self.targets.get(note['generation'])
        if (not target or body['witness'] != target.witness or event['kind'] != KIND
                or event['source'] != 'local_input' or event['seq'] != position
                or event['idempotency_key'] != _key(note) or event['event_id'] != _hash(note)):
            raise ValueError('Unbound feedback event')
        scope = note['scope']
        kind = permission.SCOPE[scope]
        if marker is not None and (marker not in runtime or runtime[marker].slot != (target.experience, kind)):
            raise ValueError('Invalid runtime observation')
        self._check_previous(note)
        ref = event['event_hash']
        evidence = ExplicitEvidence(target.experience, target.generation, target.experience_digest,
                                    ref, _hash(body), kind, position,
                                    note['action'] == 'note' and note['outcome'] != 'unknown',
                                    scope, target.witness, marker)
        self.latest[target.generation, scope] = ref
        self.index[ref] = evidence
        self.notes[ref] = note
        self.requests[_hash(note)] = ref

    def _check_previous(self, note):
        previous = self.latest.get((note['generation'], note['scope']))
        if previous != note['previous'] or (note['action'] == 'withdraw'
                                            and self.notes[previous]['action'] != 'note'):
            raise ValueError('Stale or missing previous note')

    def submit(self, generation, scope, *, previous, text=None, outcome=None, action='note'):
        note = dict(generation=generation, scope=scope, previous=previous, action=action, text=text, outcome=outcome)
        _validate(note)
        target = self.targets.get(generation)
        if not target:
            raise ValueError('Unknown or unwitnessed generation')
        request = _hash(note)
        if request in self.requests:
            return self.requests[request], True
        self._check_previous(note)
        marker = self.runtime.get((target.experience, permission.SCOPE[scope]))
        body = dict(request=note, witness=target.witness, runtime_observation=marker)
        # The unique predecessor key also arbitrates two writers racing for the same slot.
        open_ledger = EventLedger.open if self.path.exists() else EventLedger.create
        with open_ledger(self.path) as ledger:
            if ledger.verify()['head_hash'] != self.head:
                raise ValueError('Feedback changed; reload before submitting')
            result = ledger.append(KIND, body, event_id=request, source='local_input', confidence=0.,
                                   idempotency_key=_key(note))
            if result['duplicate']:
                raise ValueError('Concurrent feedback; reload before retrying')
        self._refresh()
        if self.requests.get(request) != result['event_hash']:
            raise ValueError('Committed feedback could not be verified')
        return result['event_hash'], False

    def permissions(self, decisions, *, trusted_key, expected_head):
        if _read(self.path)[1] != self.head:
            raise ValueError('Feedback changed; reload before replay')
        for entry in decisions:
            body = entry['body']
            evidence = self.index.get(body['evidence']['observation'])
            if evidence is None or evidence.scope != body['scope']:
                raise ValueError('Explicit scope mismatch')
        active = permission.replay(self.index, decisions, trusted_key=trusted_key, expected_head=expected_head)
        return {pin: item for pin, item in active.items() if self.current(item['observation'])}

    def current(self, ref):
        evidence = self.index[ref]
        return (self.latest[evidence.generation, evidence.scope] == ref and evidence.reviewable
                and self.runtime.get((evidence.experience, evidence.kind)) == evidence.runtime_observation)
