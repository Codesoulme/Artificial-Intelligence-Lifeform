"""Offline, scoped feedback permissions. A runtime observation is not a learning grant."""
from dataclasses import asdict, dataclass
import json

from .event_ledger import canonical, digest
from .generation_trace import value_witness
from .research_source_receipt import create_ed25519_receipt, verify_receipt

FORMAT = 'spora-isolated-feedback-permission-v1'
SCOPE = {'correction': 'value_feedback', 'preference': 'value_feedback', 'outcome': 'value_outcome'}


@dataclass(frozen=True)
class Evidence:
    experience: str
    generation: str
    experience_digest: str
    observation: str
    observation_digest: str
    kind: str
    position: int
    reviewable: bool

    @property
    def slot(self):
        return self.experience, self.kind


def _reviewable(event):
    if 'label_source' in event or not isinstance(event.get('text'), str) or not event['text'].strip():
        return False
    if event['kind'] == 'value_feedback':
        return (set(event) == {'kind', 'experience_id', 'observed_at', 'polarity', 'text'}
                and event['polarity'] in ('positive', 'negative'))
    return (event['kind'] == 'value_outcome' and event.get('source') == 'user'
            and event.get('outcome') in ('success', 'failure', 'mixed')
            and not set(event) - {'kind', 'experience_id', 'observed_at', 'source', 'outcome', 'text', 'score'})


def evidence_index(data, snapshot, events):
    """Accept only the exact ledger and journal already validated by verified_snapshot."""
    if (not events or snapshot['head_hash'] != events[-1]['event_hash'] or snapshot['events'] != len(events)
            or digest(data) != snapshot['journal_sha256']):
        raise ValueError('Source snapshot changed')
    rows = [json.loads(line) for line in data.splitlines()]
    witnesses = [event for event in events if event['kind'] == 'value.witness']
    first = snapshot.get('unwitnessed_prefix', len(rows))
    if len(witnesses) != snapshot.get('witnessed_events', 0) or first + len(witnesses) != len(rows):
        raise ValueError('Witness coverage mismatch')
    experiences, index = {}, {}
    for i, (row, witness) in enumerate(zip(rows[first:], witnesses, strict=True), first):
        fingerprint = value_witness(row)
        if any(witness['payload'].get(k) != v for k, v in fingerprint.items()):
            raise ValueError('Witness payload mismatch')
        if row['kind'] == 'value_experience':
            experiences[row['id']] = row['generation_event_hash'], fingerprint['sha256']
        elif row['kind'] in SCOPE.values() and row['experience_id'] in experiences:
            key = row['experience_id']
            generation, original = experiences[key]
            ref = witness['event_hash']
            index[ref] = Evidence(key, generation, original, ref, fingerprint['sha256'],
                                  row['kind'], i, _reviewable(row))
    return index


def statement(evidence, scope, action, *, parent, previous):
    if SCOPE.get(scope) != evidence.kind or not evidence.reviewable:
        raise ValueError('Evidence not reviewable for this scope')
    if action not in ('allow', 'replace', 'withdraw'):
        raise ValueError('Unsupported decision')
    return dict(format=FORMAT, action=action, scope=scope, parent=parent, previous=previous,
                evidence=asdict(evidence))


def sign(body, key):
    # A separately signed document, not a runtime claim about who authored a message.
    receipt = create_ed25519_receipt(canonical(body), source_kind='document', private_key=key, signer_id=FORMAT)
    return dict(body=body, receipt=receipt)


def fingerprint(entry):
    return digest(canonical(entry).encode('utf-8'))


def replay(index, decisions, *, trusted_key, expected_head):
    """Validate a complete externally pinned decision stream, then filter against current evidence."""
    if not isinstance(decisions, list):
        raise ValueError('Expected ordered decisions')
    head = ''
    active, latest, seen = {}, {}, {}
    for evidence in index.values():
        latest[evidence.slot] = max(evidence.position, latest.get(evidence.slot, -1))
    for entry in decisions:
        body = entry['body']
        if (set(entry) != {'body', 'receipt'} or body['parent'] != head
                or not verify_receipt(entry['receipt'], canonical(body), public_key=trusted_key,
                                      expected_source_kind='document', expected_signer_id=FORMAT)):
            raise ValueError('Untrusted decision or broken chain')
        ref = body['evidence']['observation']
        if ref not in index:
            raise ValueError('Observation not present in verified journal')
        target = index[ref]
        action, scope = body['action'], body['scope']
        slot = target.slot
        previous = active.get(slot)
        prior = previous['permission'] if previous else None
        expected = statement(target, scope, action, parent=head, previous=prior)
        if canonical(expected) != canonical(body) or (action == 'allow') != (previous is None):
            raise ValueError('Stale or conflicting permission')
        head = fingerprint(entry)
        if action == 'withdraw':
            if previous['observation'] != ref or previous['scope'] != scope:
                raise ValueError('Wrong withdrawal target')
            del active[slot]
        else:
            if target.position <= seen.get(slot, -1):
                raise ValueError('Withdrawn or superseded evidence cannot be reused')
            seen[slot] = target.position
            active[slot] = dict(observation=ref, scope=scope, permission=head)
    if head != expected_head:
        raise ValueError('Decision head mismatch')
    # A later signal is not a new grant. Pending review, even an ambiguous update
    # suspends the older candidate in that channel. Other experiences stay intact.
    return {item['permission']: item for slot, item in active.items()
            if index[item['observation']].position == latest[slot]}


def supported(active, dependencies):
    """Require every (permission, observation, purpose) of a previously derived candidate."""
    dependencies = tuple(dependencies)
    return bool(dependencies) and all(
        active.get(pin) == dict(permission=pin, observation=ref, scope=scope)
        for pin, ref, scope in dependencies
    )
