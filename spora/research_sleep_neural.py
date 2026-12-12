"""Build and gate independent tensor candidates from sleep replay claims."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

from .research_revision_projection import (
    build_projection,
    encode_phrase,
    load_projection,
    save_projection,
)


MIN_READ_CONFIDENCE = .9


@dataclass(frozen=True)
class SleepTensorCandidate:
    path: Path
    sha256: str
    roles: dict[str, str]
    holders: dict[str, str]
    lenders: dict[str, str]
    gate: dict


def mappings_from_sleep_plan(plan, *, state):
    roles = {}
    holders = {}
    relation_claims = 0
    for candidate in plan['candidates']:
        if candidate['kind'] != 'relation' or not candidate['promotable']:
            continue
        relation_claims += 1
        claim = candidate['claim']
        value = claim.get('value')
        if value is None:
            continue
        if claim.get('entity_kind') == 'role':
            roles[claim['entity']] = value
        elif claim.get('entity_kind') == 'item':
            holders[claim['entity']] = value
    return {
        'roles': roles,
        'holders': holders,
        'lenders': dict(state.lenders),
        'relation_claims': relation_claims,
    }


def _read_mapping(projection, bank, mapping, embedding, tokenizer):
    results = []
    for key, expected in sorted(mapping.items()):
        query = encode_phrase(embedding, tokenizer, key)
        actual, confidence = projection.read_label(bank, query)
        results.append({
            'key': key,
            'expected': expected,
            'actual': actual,
            'confidence': confidence,
            'passed': actual == expected and confidence >= MIN_READ_CONFIDENCE,
        })
    return results


def evaluate_sleep_projection(projection, mappings, embedding, tokenizer):
    roles = _read_mapping(
        projection,
        projection.role_bank,
        mappings['roles'],
        embedding,
        tokenizer,
    )
    holders = _read_mapping(
        projection,
        projection.holder_bank,
        mappings['holders'],
        embedding,
        tokenizer,
    )
    lenders = _read_mapping(
        projection,
        projection.lender_bank,
        mappings['lenders'],
        embedding,
        tokenizer,
    )
    return {
        'roles': roles,
        'holders': holders,
        'lenders': lenders,
        'passed': all(
            row['passed']
            for group in (roles, holders, lenders)
            for row in group
        ),
    }


def build_sleep_tensor_candidate(plan, state, embedding, tokenizer, output):
    if embedding is None or tokenizer is None:
        raise ValueError('Sleep tensor candidate requires token embeddings')
    mappings = mappings_from_sleep_plan(plan, state=state)
    if not (mappings['roles'] or mappings['holders'] or mappings['lenders']):
        raise ValueError('Sleep plan contains no promotable tensor relations')
    if mappings['roles'] != state.roles:
        raise ValueError('Sleep role candidate does not cover current role memory')
    if mappings['holders'] != state.holders:
        raise ValueError('Sleep holder candidate does not cover current item memory')

    projection, _, _ = build_projection(
        embedding,
        tokenizer,
        mappings['roles'],
        mappings['holders'],
        mappings['lenders'],
    )
    gate = evaluate_sleep_projection(
        projection,
        mappings,
        embedding,
        tokenizer,
    )
    output = Path(output)
    if output.exists():
        raise FileExistsError('Preserve the previous sleep tensor candidate')
    save_projection(projection, output)
    loaded = load_projection(output)
    replay = evaluate_sleep_projection(
        loaded,
        mappings,
        embedding,
        tokenizer,
    )
    gate['reload_passed'] = replay['passed']
    gate['passed'] = gate['passed'] and replay['passed']
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    return SleepTensorCandidate(
        path=output,
        sha256=digest,
        roles=mappings['roles'],
        holders=mappings['holders'],
        lenders=mappings['lenders'],
        gate={
            **gate,
            'relation_claims': mappings['relation_claims'],
            'read_confidence_minimum': MIN_READ_CONFIDENCE,
        },
    )
