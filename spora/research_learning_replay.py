"""Single-trial, synthetic correction replay. Never dispatch training or retry work on recovery."""
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3

from . import learning_execution_permit as permit
from .event_ledger import EventLedger, canonical, digest
from .research_feedback_permission import fingerprint
from .working_checkpoint_lock import lock_working_checkpoint


def _decode(data):
    value = json.loads(data)
    if canonical(value).encode() != data:
        raise ValueError('expected canonical trial JSON')
    return value


@dataclass(frozen=True)
class TrialInputs:
    parent: bytes
    config: bytes
    split: bytes
    samples: bytes

    def __post_init__(self):
        if not all(isinstance(data, bytes) for data in (self.parent, self.config, self.split, self.samples)):
            raise ValueError('immutable input bytes required')

    @classmethod
    def load(cls, directory):
        root = Path(directory)
        names = ('parent', 'config', 'split', 'samples')
        return cls(*((root / (name + '.json')).read_bytes() for name in names))

    def unpack(self):
        parent, config, split, rows = map(_decode, (self.parent, self.config, self.split, self.samples))
        if (not isinstance(parent, dict) or not parent or not all(isinstance(x, str) and x.strip()
                for pair in parent.items() for x in pair) or config != {'mode': 'exact-correction'}):
            raise ValueError('invalid synthetic parent or configuration')
        if not isinstance(rows, list) or not rows or any(
                not isinstance(row, dict) or set(row) != {'permission', 'observation', 'question', 'correction'}
                or not all(isinstance(v, str) and v.strip() for v in row.values()) for row in rows):
            raise ValueError('invalid correction samples')
        questions = [row['question'] for row in rows]
        if (len(set(questions)) != len(rows) or set(questions) & parent.keys()
                or split != dict(corrections=[row['observation'] for row in rows], regression=sorted(parent))):
            raise ValueError('incorrect sample order or overlapping split')
        return parent, rows

    def dependencies(self):
        _, rows = self.unpack()
        return [(row['permission'], row['observation'], 'correction') for row in rows]

    def job(self):
        return dict(parent_checkpoint_sha256=digest(self.parent), purpose=permit.TRIAL_PURPOSE,
                    policy_version='isolated-replay-v1', candidate_config_sha256=fingerprint(dict(
                        config=digest(self.config), split=digest(self.split), samples=digest(self.samples))))

    def check_sources(self, state, links, binding):
        if tuple(self.dependencies()) != links or any(binding[k] != v for k, v in self.job().items()):
            raise ValueError('declared trial differs from measured inputs')
        _, rows = self.unpack()
        for row in rows:
            ref = row['observation']
            generation = state.book.index[ref].generation
            if (state.records[generation]['user_input'] != row['question']
                    or state.book.notes[ref]['text'] != row['correction']):
                raise ValueError('sample differs from reviewed content')

    def admit(self, ledger, envelope, *, public_key, review, pins, expected_head):
        return ledger.consume(envelope, public_key=public_key, review=review, pins=pins,
                              dependencies=self.dependencies(), job=self.job(), expected_head=expected_head,
                              trial_inputs=self)

    def artifacts(self):
        """Read-only oracle for the synthetic table, not a learned model score."""
        parent, rows = self.unpack()
        candidate = parent | {row['question']: row['correction'] for row in rows}
        checks = dict(retained=[candidate[q] == parent[q] for q in sorted(parent)],
                      corrected=[candidate[r['question']] == r['correction'] for r in rows])
        return dict(candidate=canonical(candidate).encode(), parameter_delta=canonical([]).encode(),
                    regression_result=canonical(checks).encode())

    def observed(self, artifacts):
        if artifacts != self.artifacts():
            raise ValueError('trial artifacts differ from replay')
        return dict(status='completed', actual_source_set_sha256=fingerprint(sorted(self.dependencies())),
                    **{name + '_sha256': digest(data) for name, data in artifacts.items()})


def _registration(events, envelope, public_key, inputs):
    body, receipt = permit._unpack(envelope)
    permit._validate_permit(body)
    # Historical verification is not a new admission. Expiry must not erase a recorded use.
    permit._verify_signature(body, receipt, public_key, permit.PERMIT_FORMAT)
    if (len(events) not in (2, 3) or events[0]['kind'] != permit.GENESIS
            or events[1]['kind'] != permit.USE_EVENT or events[0]['event_hash'] != body['use_head']
            or events[1]['event_id'] != body['nonce'] or events[1]['idempotency_key'] != 'permit:' + body['nonce']
            or any(event['source'] != 'research-gateway' for event in events)):
        raise ValueError('missing or mismatched trial registration')
    payload = dict(permit_sha256=fingerprint(body), source_set_sha256=fingerprint(sorted(inputs.dependencies())),
                   isolated_trial=True)
    if (events[1]['payload'] != payload or body['source_set_sha256'] != payload['source_set_sha256']
            or any(body[k] != v for k, v in inputs.job().items())):
        raise ValueError('trial inputs differ from registration')
    return dict(payload, execution_event_hash=events[1]['event_hash'])


def reconcile(ledger, *, expected_head, envelope, public_key, inputs, outcome_key, artifacts=None,
              incoming=None):
    """Read the pinned history or register one independently verified terminal receipt."""
    path = ledger.path
    with lock_working_checkpoint(path):
        mode = 'ro' if incoming is None else 'rw'
        with EventLedger(path, sqlite3.connect(path.as_uri() + '?mode=' + mode, uri=True)) as db:
            db.connection.execute('BEGIN')
            if db.verify()['head_hash'] != expected_head:
                raise ValueError('trial ledger head mismatch')
            events = db.events()
            use = _registration(events, envelope, public_key, inputs)
            ref = use['execution_event_hash']
            result = dict(head=expected_head, execution_event_hash=ref, status='pending')
            if len(events) == 2 and incoming is None:
                return result
            if len(events) == 3:
                event = events[2]
                if (event['kind'] != permit.OUTCOME_EVENT or event['idempotency_key'] != 'terminal:' + ref
                        or event['event_id'] != fingerprint(event['payload'])
                        or (incoming is not None and canonical(incoming) != canonical(event['payload']))):
                    raise ValueError('conflicting terminal receipt')
                signed = event['payload']
            else:
                signed = json.loads(canonical(incoming))
            observed = inputs.observed(artifacts)
            verified = permit.verify_outcome(signed, public_key=outcome_key, use=use, **observed)
            if len(events) == 2:
                db.connection.rollback()
                added = db.append(permit.OUTCOME_EVENT, signed, event_id=fingerprint(signed),
                                  source='research-gateway', idempotency_key='terminal:' + ref)
                if added['duplicate']:
                    raise ValueError('competing terminal receipt')
                result['head'] = added['event_hash']
            return dict(result, status=verified['status'])
