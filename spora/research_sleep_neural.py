"""Build and gate independent tensor candidates from sleep replay claims."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import statistics
import time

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


@dataclass(frozen=True)
class SleepTensorComparison:
    current: dict
    candidate: dict
    structural_gate: dict
    language_gate: dict
    publish_ready: bool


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


def _projection_scalars(projection):
    return (
        projection.role_bank.keys.numel()
        + projection.role_bank.values.numel()
        + projection.holder_bank.keys.numel()
        + projection.holder_bank.values.numel()
        + projection.lender_bank.keys.numel()
        + projection.lender_bank.values.numel()
        + projection.vectors.numel()
    )


def _projection_report(projection, path, mappings, embedding, tokenizer, *, repeats):
    groups = {
        'roles': (projection.role_bank, mappings['roles']),
        'holders': (projection.holder_bank, mappings['holders']),
        'lenders': (projection.lender_bank, mappings['lenders']),
    }
    reads = {}
    queries = {}
    for name, (bank, mapping) in groups.items():
        rows = []
        encoded = []
        for key, expected in sorted(mapping.items()):
            query = encode_phrase(embedding, tokenizer, key)
            encoded.append((key, expected, query))
            actual, confidence = projection.read_label(bank, query)
            rows.append({
                'key': key,
                'expected': expected,
                'actual': actual,
                'confidence': confidence,
                'passed': actual == expected and confidence >= MIN_READ_CONFIDENCE,
            })
        reads[name] = rows
        queries[name] = (bank, encoded)
    latencies = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        for bank, rows in queries.values():
            for _, _, query in rows:
                projection.read_label(bank, query)
        latencies.append(time.perf_counter_ns() - started)
    confidences = [
        row['confidence']
        for group in reads.values()
        for row in group
    ]
    return {
        'path': str(path),
        'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        'file_bytes': Path(path).stat().st_size,
        'scalars': _projection_scalars(projection),
        'reads': reads,
        'passed': all(
            row['passed']
            for group in reads.values()
            for row in group
        ),
        'minimum_confidence': min(confidences, default=1.),
        'median_read_latency_ns': statistics.median(latencies),
        'read_rounds': repeats,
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


def compare_sleep_tensor_candidate(current_path, candidate_path, plan, state,
                                   embedding, tokenizer, *, repeats=32,
                                   language_gate=None):
    if type(repeats) is not int or not 4 <= repeats <= 512:
        raise ValueError('Tensor comparison repeats must be between 4 and 512')
    mappings = mappings_from_sleep_plan(plan, state=state)
    current = _projection_report(
        load_projection(current_path),
        current_path,
        mappings,
        embedding,
        tokenizer,
        repeats=repeats,
    )
    candidate = _projection_report(
        load_projection(candidate_path),
        candidate_path,
        mappings,
        embedding,
        tokenizer,
        repeats=repeats,
    )
    mismatches = []
    for group in ('roles', 'holders', 'lenders'):
        current_rows = {row['key']: row for row in current['reads'][group]}
        candidate_rows = {row['key']: row for row in candidate['reads'][group]}
        for key in sorted(set(current_rows) | set(candidate_rows)):
            left = current_rows.get(key)
            right = candidate_rows.get(key)
            if left is None or right is None or left['actual'] != right['actual']:
                mismatches.append({
                    'group': group,
                    'key': key,
                    'current': None if left is None else left['actual'],
                    'candidate': None if right is None else right['actual'],
                })
    size_ratio = candidate['file_bytes'] / max(1, current['file_bytes'])
    latency_ratio = (
        candidate['median_read_latency_ns']
        / max(1, current['median_read_latency_ns'])
    )
    structural_gate = {
        'current_passed': current['passed'],
        'candidate_passed': candidate['passed'],
        'output_mismatches': mismatches,
        'no_output_regression': not mismatches,
        'size_ratio': size_ratio,
        'size_within_limit': size_ratio <= 1.05,
        'latency_ratio': latency_ratio,
        'latency_within_limit': latency_ratio <= 1.5,
    }
    structural_gate['passed'] = all((
        structural_gate['current_passed'],
        structural_gate['candidate_passed'],
        structural_gate['no_output_regression'],
        structural_gate['size_within_limit'],
        structural_gate['latency_within_limit'],
    ))
    gate = dict(language_gate or {})
    turns = gate.get('turns')
    cases = gate.get('cases')
    language_passed = (
        bool(gate.get('passed'))
        and type(turns) is int
        and turns >= 300
        and type(cases) is int
        and cases >= 60
    )
    language = {
        'provided': language_gate is not None,
        'passed': language_passed,
        'turns': turns,
        'cases': cases,
        'required_turns': 300,
        'required_cases': 60,
        'report': gate,
    }
    return SleepTensorComparison(
        current=current,
        candidate=candidate,
        structural_gate=structural_gate,
        language_gate=language,
        publish_ready=structural_gate['passed'] and language_passed,
    )
