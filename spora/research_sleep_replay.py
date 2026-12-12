"""Bounded replay and evidence validation for revision-memory sleep."""

import hashlib
import json

from .research_revision_ledger import SOURCE_CONFIDENCE


REPLAY_KINDS = {
    'fact.recorded',
    'fact.conflict_resolved',
    'memory.changed',
    'time.changed',
    'constraint.changed',
    'constraint.lifecycle_changed',
}


def _canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
        allow_nan=False,
    )


def _candidate_id(kind, claim):
    digest = hashlib.sha256(
        _canonical({'kind': kind, 'claim': claim}).encode('utf-8')
    ).hexdigest()
    return f'sleep-{digest[:24]}'


def _event_salience(event):
    score = SOURCE_CONFIDENCE.get(event['source'], .1)
    if event['kind'] in {
        'fact.conflict_resolved',
        'memory.changed',
        'constraint.changed',
        'constraint.lifecycle_changed',
    }:
        score += .25
    if event['payload'].get('operation') == 'undo':
        score += .5
    return min(1.5, score)


def select_replay_events(state, *, budget=64, after_version=0, ledger_events=None):
    if type(budget) is not int or not 1 <= budget <= 256:
        raise ValueError('Sleep replay budget must be between 1 and 256')
    if type(after_version) is not int or after_version < 0:
        raise ValueError('Sleep replay start version must be nonnegative')
    events = (
        state.all_ledger_events()
        if ledger_events is None
        else ledger_events
    )
    rows = [
        event for event in events
        if event['state_version'] >= after_version
        and event['kind'] in REPLAY_KINDS
    ]
    rows.sort(
        key=lambda event: (
            _event_salience(event),
            event['state_version'],
        ),
        reverse=True,
    )
    return rows[:budget]


def _candidate_source(events):
    best = max(
        events,
        key=lambda event: (
            SOURCE_CONFIDENCE.get(event['source'], 0),
            event['state_version'],
        ),
    )
    return best['source'], SOURCE_CONFIDENCE.get(best['source'], .1)


def _evidence_ids(events, limit=16):
    return [
        event['event_id']
        for event in sorted(events, key=lambda item: item['state_version'])[-limit:]
    ]


def _fact_candidates(state, selected, ledger_events=None):
    ledger_events = (
        state.all_ledger_events()
        if ledger_events is None
        else ledger_events
    )
    groups = {}
    all_events = {}
    for event in ledger_events:
        if event['kind'] == 'fact.recorded':
            fact = event['payload']['fact']
            all_events.setdefault(fact, []).append(event)
    for event in selected:
        if event['kind'] == 'fact.recorded':
            groups.setdefault(event['payload']['fact'], []).append(event)
        elif event['kind'] == 'fact.conflict_resolved':
            fact = event['payload']['fact']
            groups.setdefault(fact, []).extend(all_events.get(fact, []))

    candidates = []
    for fact, events in groups.items():
        if not events:
            continue
        evidence = all_events.get(fact, events)
        source, confidence = _candidate_source(evidence)
        conflict = fact in state.fact_conflicts
        status = (
            'conflict'
            if conflict
            else 'confirmed'
            if source in {'user_confirmation', 'user_statement', 'tool_receipt', 'document'}
            else 'hypothesis'
        )
        claim = {'fact': fact, 'value': state.facts.get(fact)}
        last_record = evidence[-1]['payload']
        candidates.append({
            'candidate_id': _candidate_id('fact', claim),
            'kind': 'fact',
            'claim': claim,
            'evidence_ids': _evidence_ids(evidence),
            'status': status,
            'salience': max(_event_salience(event) for event in events),
            'uncertainty': min(1., 1-confidence + (.25 if conflict else 0)),
            'reuse_prediction': .8,
            'valid_time': last_record.get('recorded_at_utc'),
            'observed_time': last_record.get('recorded_at_utc'),
            'source': source,
            'supersedes': _evidence_ids(evidence[:-1]),
        })
    return candidates


def _relation_candidates(state, selected, ledger_events=None):
    ledger_events = (
        state.all_ledger_events()
        if ledger_events is None
        else ledger_events
    )
    groups = {}
    all_events = {}
    for event in ledger_events:
        if event['kind'] == 'memory.changed':
            key = event['payload']['key']
            all_events.setdefault(key, []).append(event)
    for event in selected:
        if event['kind'] == 'memory.changed':
            groups.setdefault(event['payload']['key'], []).append(event)

    candidates = []
    for key, events in groups.items():
        sample = events[-1]['payload']
        entity_kind = sample['entity_kind']
        entity = sample['entity']
        current = (
            state.roles.get(entity)
            if entity_kind == 'role'
            else state.holders.get(entity)
        )
        evidence = all_events.get(key, events)
        source, confidence = _candidate_source(evidence)
        conflict = key in state.conflicts
        claim = {
            'entity_kind': entity_kind,
            'entity': entity,
            'value': current,
        }
        candidates.append({
            'candidate_id': _candidate_id('relation', claim),
            'kind': 'relation',
            'claim': claim,
            'evidence_ids': _evidence_ids(evidence),
            'status': (
                'conflict'
                if conflict
                else 'confirmed'
                if source in {'user_confirmation', 'user_statement', 'tool_receipt', 'document'}
                else 'hypothesis'
            ),
            'salience': max(_event_salience(event) for event in events) + .1,
            'uncertainty': min(1., 1-confidence + (.25 if conflict else 0)),
            'reuse_prediction': .7,
            'valid_time': sample.get('recorded_at_utc'),
            'observed_time': events[-1]['recorded_at_utc'],
            'source': source,
            'supersedes': _evidence_ids(evidence[:-1]),
        })
    return candidates


def _time_candidate(state, selected, ledger_events=None):
    events = [event for event in selected if event['kind'] == 'time.changed']
    if not events:
        return []
    evidence = [
        event for event in (
            state.all_ledger_events()
            if ledger_events is None
            else ledger_events
        )
        if event['kind'] == 'time.changed'
    ]
    claim = {'time': state.time_value}
    return [{
        'candidate_id': _candidate_id('time', claim),
        'kind': 'time',
        'claim': claim,
        'evidence_ids': _evidence_ids(evidence),
        'status': 'confirmed' if state.time_value is not None else 'hypothesis',
        'salience': .6,
        'uncertainty': 0.,
        'reuse_prediction': .4,
        'valid_time': evidence[-1]['payload'].get('new_value'),
        'observed_time': evidence[-1]['recorded_at_utc'],
        'source': evidence[-1]['source'],
        'supersedes': _evidence_ids(evidence[:-1]),
    }]


def _constraint_candidates(state, selected, ledger_events=None):
    events = [event for event in selected if event['kind'] == 'constraint.changed']
    if not events:
        return []
    compiled = state.constraint_state()
    candidates = []
    seen = set()
    for event in events:
        family = event['payload'].get('family')
        if family in seen:
            continue
        seen.add(family)
        claim = {'family': family, 'value': compiled.active.get(family)}
        evidence = [
            item for item in (
                state.all_ledger_events()
                if ledger_events is None
                else ledger_events
            )
            if item['kind'] == 'constraint.changed'
            and item['payload'].get('family') == family
        ]
        candidates.append({
            'candidate_id': _candidate_id('constraint', claim),
            'kind': 'constraint',
            'claim': claim,
            'evidence_ids': _evidence_ids(evidence),
            'status': 'confirmed' if claim['value'] is not None else 'hypothesis',
            'salience': .7,
            'uncertainty': 0.,
            'reuse_prediction': .8,
            'valid_time': event['payload'].get('turn'),
            'observed_time': event['recorded_at_utc'],
            'source': event['source'],
            'supersedes': _evidence_ids(evidence[:-1]),
        })
    return candidates


def build_sleep_candidates(state, selected, ledger_events=None):
    ledger_events = (
        state.all_ledger_events()
        if ledger_events is None
        else ledger_events
    )
    candidates = []
    candidates.extend(_fact_candidates(state, selected, ledger_events))
    candidates.extend(_relation_candidates(state, selected, ledger_events))
    candidates.extend(_time_candidate(state, selected, ledger_events))
    candidates.extend(_constraint_candidates(state, selected, ledger_events))
    unique = {}
    for candidate in candidates:
        unique.setdefault(
            (candidate['kind'], _canonical(candidate['claim'])),
            candidate,
        )
    return list(unique.values())


def validate_sleep_candidates(state, candidates, ledger_events=None):
    ledger_events = (
        state.all_ledger_events()
        if ledger_events is None
        else ledger_events
    )
    by_id = {event['event_id']: event for event in ledger_events}
    claims = set()
    validated = []
    for candidate in candidates:
        reasons = []
        key = (candidate['kind'], _canonical(candidate['claim']))
        if key in claims:
            reasons.append('duplicate_claim')
        claims.add(key)
        if candidate['status'] == 'conflict':
            reasons.append('unresolved_conflict')
        evidence = [
            by_id[event_id]
            for event_id in candidate['evidence_ids']
            if event_id in by_id
        ]
        if len(evidence) != len(candidate['evidence_ids']) or not evidence:
            reasons.append('missing_evidence')

        claim = candidate['claim']
        if candidate['kind'] == 'fact':
            if state.facts.get(claim['fact']) != claim['value']:
                reasons.append('stale_fact_claim')
            if not any(
                event['kind'] == 'fact.recorded'
                and event['payload'].get('fact') == claim['fact']
                and event['payload'].get('value') == claim['value']
                for event in evidence
            ):
                reasons.append('unsupported_fact_claim')
        elif candidate['kind'] == 'relation':
            current = (
                state.roles.get(claim['entity'])
                if claim['entity_kind'] == 'role'
                else state.holders.get(claim['entity'])
            )
            if current != claim['value']:
                reasons.append('stale_relation_claim')
            if not any(
                event['kind'] == 'memory.changed'
                and event['payload'].get('key')
                == f"{claim['entity_kind']}:{claim['entity']}"
                and event['payload'].get('new_value') == claim['value']
                for event in evidence
            ):
                reasons.append('unsupported_relation_claim')
        elif candidate['kind'] == 'time':
            if state.time_value != claim['time']:
                reasons.append('stale_time_claim')
            if not any(
                event['kind'] == 'time.changed'
                and event['payload'].get('new_value') == claim['time']
                for event in evidence
            ):
                reasons.append('unsupported_time_claim')
        elif candidate['kind'] == 'constraint':
            active = state.constraint_state().active
            if active.get(claim['family']) != claim['value']:
                reasons.append('stale_constraint_claim')
            if not any(
                event['kind'] == 'constraint.changed'
                and event['payload'].get('family') == claim['family']
                and event['payload'].get('new_value') == claim['value']
                for event in evidence
            ):
                reasons.append('unsupported_constraint_claim')

        row = {
            **candidate,
            'validation': {
                'passed': not reasons,
                'reasons': reasons,
            },
            'promotable': not reasons,
        }
        validated.append(row)
    return validated


def plan_sleep_replay(state, *, budget=64, after_version=0):
    ledger_events = state.all_ledger_events()
    selected = select_replay_events(
        state,
        budget=budget,
        after_version=after_version,
        ledger_events=ledger_events,
    )
    candidates = build_sleep_candidates(state, selected, ledger_events)
    candidates = validate_sleep_candidates(state, candidates, ledger_events)
    return {
        'ledger_head_hash': state.ledger_head_hash,
        'budget': budget,
        'after_version': after_version,
        'selected_events': [
            {
                'event_id': event['event_id'],
                'state_version': event['state_version'],
                'kind': event['kind'],
                'source': event['source'],
                'event_hash': event['event_hash'],
            }
            for event in selected
        ],
        'candidates': candidates,
        'summary': {
            'selected_events': len(selected),
            'candidates': len(candidates),
            'promotable': sum(candidate['promotable'] for candidate in candidates),
            'conflicts': sum(
                candidate['status'] == 'conflict'
                for candidate in candidates
            ),
        },
    }
