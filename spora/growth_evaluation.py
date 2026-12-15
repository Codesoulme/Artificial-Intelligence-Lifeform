"""Multi-dimension, read-only growth evaluation and publication gate."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path

from .growth_audit import load_growth_manifest, verify_growth_manifest
from .growth_ui_replay import verify_ui_replay


FORMAT = 'spora-growth-evaluation-v1'
PROTOCOL_FORMAT = 'spora-growth-evaluation-protocol-v1'
CASE_SPLIT_FORMAT = 'spora-growth-case-split-v1'
DIMENSIONS = (
    'new_capability',
    'old_capability',
    'temporal_continuity',
    'natural_generation',
    'recovery',
    'cost',
    'rollback',
)
SPLITS = ('development', 'heldout_new', 'heldout_regression', 'recovery')
_HEX = set('0123456789abcdef')


def file_sha256(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f'Evaluation artifact is missing: {path}')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
        allow_nan=False,
    )


def _digest(value):
    return hashlib.sha256(_canonical(value).encode('utf-8')).hexdigest()


def growth_case_digest(cases):
    if not isinstance(cases, list) or not cases:
        raise ValueError('Growth case list must be non-empty')
    return _digest(cases)


def _is_sha256(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and set(value.lower()) <= _HEX
    )


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{label} must be numeric')
    if not math.isfinite(float(value)):
        raise ValueError(f'{label} must be finite')
    return float(value)


def _read_json(path, label):
    path = Path(path).resolve()
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f'{label} is unreadable') from error
    if not isinstance(value, dict):
        raise ValueError(f'{label} must be an object')
    return value, path


def load_protocol(path):
    protocol, path = _read_json(path, 'Growth evaluation protocol')
    if protocol.get('format') != PROTOCOL_FORMAT:
        raise ValueError('Unsupported growth evaluation protocol')
    dimensions = protocol.get('dimensions')
    if not isinstance(dimensions, dict) or set(dimensions) != set(DIMENSIONS):
        raise ValueError('Growth protocol dimensions are incomplete')
    splits = protocol.get('splits')
    if not isinstance(splits, list) or any(
        not isinstance(item, dict) for item in splits
    ):
        raise ValueError('Growth protocol splits are invalid')
    names = [item.get('name') for item in splits]
    if names != list(SPLITS) or len(set(names)) != len(SPLITS):
        raise ValueError('Growth protocol split order is invalid')
    if any(
        not isinstance(item.get('role'), str)
        or not item['role']
        or type(item.get('sealed')) is not bool
        for item in splits
    ):
        raise ValueError('Growth protocol split role or sealed flag is invalid')
    for dimension in DIMENSIONS:
        row = dimensions[dimension]
        if not isinstance(row, dict) or row.get('kind') not in {
            'delta', 'boolean', 'budget',
        }:
            raise ValueError(f'Growth protocol dimension is invalid: {dimension}')
    return protocol, path


def artifact_bundle_sha256(primary_sha256, components):
    return _digest({
        'format': 'spora-artifact-bundle-v1',
        'primary_sha256': primary_sha256,
        'components': [
            {'name': row['name'], 'sha256': row['sha256']}
            for row in sorted(components, key=lambda item: item['name'])
        ],
    })


def _artifact(value, label):
    if not isinstance(value, dict):
        return {
            'status': 'incomplete',
            'label': label,
            'reason': 'artifact_missing',
        }
    path = value.get('path')
    if not isinstance(path, str) or not path:
        return {
            'status': 'incomplete',
            'label': label,
            'reason': 'artifact_path_missing',
        }
    resolved = Path(path).resolve()
    if not resolved.is_file():
        return {
            'status': 'incomplete',
            'label': label,
            'path': str(resolved),
            'reason': 'artifact_missing',
        }
    actual = file_sha256(resolved)
    claimed = value.get('sha256')
    if claimed is not None and claimed != actual:
        return {
            'status': 'rejected',
            'label': label,
            'path': str(resolved),
            'actual_sha256': actual,
            'claimed_sha256': claimed,
            'reason': 'artifact_digest_mismatch',
        }
    raw_components = value.get('components', [])
    if not isinstance(raw_components, list):
        return {
            'status': 'rejected',
            'label': label,
            'path': str(resolved),
            'sha256': actual,
            'reason': 'artifact_components_invalid',
        }
    components = []
    names = set()
    component_reasons = []
    for component in raw_components:
        if not isinstance(component, dict):
            component_reasons.append('artifact_component_invalid')
            continue
        name = component.get('name')
        component_path = component.get('path')
        if (
            not isinstance(name, str)
            or not name
            or name in names
            or not isinstance(component_path, str)
            or not component_path
        ):
            component_reasons.append('artifact_component_invalid')
            continue
        names.add(name)
        component_resolved = Path(component_path).resolve()
        if not component_resolved.is_file():
            components.append({
                'name': name,
                'path': str(component_resolved),
                'status': 'incomplete',
                'reason': 'artifact_component_missing',
            })
            component_reasons.append('artifact_component_missing')
            continue
        component_sha256 = file_sha256(component_resolved)
        component_claimed = component.get('sha256')
        if component_claimed is not None and component_claimed != component_sha256:
            components.append({
                'name': name,
                'path': str(component_resolved),
                'status': 'rejected',
                'sha256': component_sha256,
                'claimed_sha256': component_claimed,
                'reason': 'artifact_component_digest_mismatch',
            })
            component_reasons.append('artifact_component_digest_mismatch')
            continue
        components.append({
            'name': name,
            'path': str(component_resolved),
            'status': 'verified',
            'sha256': component_sha256,
            'bytes': component_resolved.stat().st_size,
        })
    bundle_sha256 = artifact_bundle_sha256(
        actual, [row for row in components if row['status'] == 'verified']
    )
    artifact_status = (
        'rejected'
        if any('digest_mismatch' in reason or 'invalid' in reason for reason in component_reasons)
        else 'incomplete' if component_reasons
        else 'verified'
    )
    return {
        'status': artifact_status,
        'label': label,
        'path': str(resolved),
        'sha256': actual,
        'bundle_sha256': bundle_sha256,
        'bytes': resolved.stat().st_size,
        'components': components,
        'reasons': sorted(set(component_reasons)),
    }


def _evidence(value):
    if not isinstance(value, list) or not value:
        return {'status': 'incomplete', 'reason': 'evidence_missing'}
    if any(not isinstance(item, str) or not item for item in value):
        return {'status': 'rejected', 'reason': 'evidence_invalid'}
    return {'status': 'present', 'items': list(value)}


def _case_splits(protocol, observation):
    cases = observation.get('cases')
    if not isinstance(cases, dict):
        return {
            'status': 'incomplete',
            'reason': 'case_splits_missing',
            'splits': {},
        }
    expected_splits = {item['name']: item for item in protocol['splits']}
    rows = {}
    reasons = []
    seen_case_ids = {}
    seen_group_ids = {}
    seen_payload_digests = {}
    for split in SPLITS:
        row = cases.get(split)
        if not isinstance(row, dict):
            rows[split] = {'status': 'incomplete', 'reason': 'split_missing'}
            reasons.append(f'{split}:split_missing')
            continue
        count = row.get('count')
        case_digest = row.get('case_digest')
        artifact = _artifact(row.get('artifact'), f'cases:{split}')
        split_reasons = []
        if type(count) is not int or count < 1:
            split_reasons.append('count_invalid')
        if not _is_sha256(case_digest):
            split_reasons.append('case_digest_invalid')
        if artifact['status'] != 'verified':
            split_reasons.append(f'artifact_{artifact["status"]}')

        manifest_cases = []
        group_ids = set()
        if artifact['status'] == 'verified':
            try:
                manifest = json.loads(
                    Path(artifact['path']).read_text(encoding='utf-8')
                )
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                manifest = None
                split_reasons.append('case_manifest_unreadable')
            if isinstance(manifest, dict):
                expected = expected_splits[split]
                if manifest.get('format') != CASE_SPLIT_FORMAT:
                    split_reasons.append('case_manifest_format_invalid')
                if manifest.get('split') != split:
                    split_reasons.append('case_manifest_split_mismatch')
                if manifest.get('role') != expected['role']:
                    split_reasons.append('case_manifest_role_mismatch')
                if manifest.get('sealed') is not expected['sealed']:
                    split_reasons.append('case_manifest_sealed_mismatch')
                manifest_cases = manifest.get('cases')
                if not isinstance(manifest_cases, list) or not manifest_cases:
                    split_reasons.append('case_records_invalid')
                    manifest_cases = []
                else:
                    local_case_ids = set()
                    for case in manifest_cases:
                        if not isinstance(case, dict):
                            split_reasons.append('case_record_invalid')
                            continue
                        case_id = case.get('case_id')
                        group_id = case.get('independence_group_id')
                        payload = case.get('payload')
                        if not isinstance(case_id, str) or not case_id.strip():
                            split_reasons.append('case_id_invalid')
                            continue
                        if case_id in local_case_ids:
                            split_reasons.append('case_id_duplicate')
                        local_case_ids.add(case_id)
                        previous_split = seen_case_ids.get(case_id)
                        if previous_split is not None and previous_split != split:
                            split_reasons.append('case_id_overlap')
                        seen_case_ids[case_id] = split
                        if not isinstance(group_id, str) or not group_id.strip():
                            split_reasons.append('independence_group_id_invalid')
                        else:
                            group_ids.add(group_id)
                            previous_split = seen_group_ids.get(group_id)
                            if previous_split is not None and previous_split != split:
                                split_reasons.append('independence_group_overlap')
                            seen_group_ids[group_id] = split
                        if not isinstance(payload, dict) or not payload:
                            split_reasons.append('case_payload_invalid')
                        else:
                            try:
                                payload_digest = _digest(payload)
                            except (TypeError, ValueError):
                                split_reasons.append('case_payload_not_canonical')
                            else:
                                previous_split = seen_payload_digests.get(payload_digest)
                                if previous_split is not None and previous_split != split:
                                    split_reasons.append('case_payload_overlap')
                                seen_payload_digests[payload_digest] = split
                if isinstance(manifest_cases, list) and manifest_cases:
                    if type(count) is int and count != len(manifest_cases):
                        split_reasons.append('case_count_mismatch')
                    if _is_sha256(case_digest):
                        try:
                            actual_case_digest = growth_case_digest(manifest_cases)
                        except (TypeError, ValueError):
                            split_reasons.append('case_content_not_canonical')
                        else:
                            if case_digest != actual_case_digest:
                                split_reasons.append('case_digest_mismatch')

        split_reasons = sorted(set(split_reasons))
        reasons.extend(f'{split}:{reason}' for reason in split_reasons)
        rows[split] = {
            'count': count,
            'case_digest': case_digest,
            'artifact': artifact,
            'independence_groups': len(group_ids),
            'status': 'verified' if not split_reasons else 'rejected',
            'reasons': split_reasons,
        }
    sealed_digests = [
        rows[name].get('case_digest') for name in ('heldout_new', 'heldout_regression', 'recovery')
    ]
    if all(_is_sha256(value) for value in sealed_digests) and len(set(sealed_digests)) != len(sealed_digests):
        reasons.append('sealed_case_digest_reused')
    return {
        'status': 'verified' if not reasons else 'incomplete',
        'reason': None if not reasons else reasons,
        'splits': rows,
    }


def _delta_dimension(name, spec, row):
    if not isinstance(row, dict):
        return {
            'status': 'incomplete',
            'passed': False,
            'reason': 'dimension_missing',
            'reasons': ['dimension_missing'],
        }
    evidence = _evidence(row.get('evidence'))
    try:
        baseline = _finite(row.get('baseline'), f'{name}.baseline')
        candidate = _finite(row.get('candidate'), f'{name}.candidate')
    except ValueError as error:
        return {
            'status': 'incomplete',
            'passed': False,
            'reason': str(error),
            'evidence': evidence,
            'reasons': [str(error)],
        }
    delta = candidate - baseline
    minimum = _finite(spec.get('minimum_delta'), f'{name}.minimum_delta')
    passed = delta >= minimum and evidence['status'] == 'present'
    reasons = []
    if delta < minimum:
        reasons.append('delta_below_threshold')
    if evidence['status'] != 'present':
        reasons.append(evidence['reason'])
    return {
        'status': 'passed' if passed else 'rejected',
        'passed': passed,
        'baseline': baseline,
        'candidate': candidate,
        'delta': delta,
        'minimum_delta': minimum,
        'evidence': evidence,
        'reasons': reasons,
    }


def _boolean_dimension(name, spec, row):
    if not isinstance(row, dict):
        return {
            'status': 'incomplete',
            'passed': False,
            'reason': 'dimension_missing',
            'reasons': ['dimension_missing'],
        }
    passed = row.get('passed') is True
    evidence = _evidence(row.get('evidence'))
    reasons = []
    required_quality = spec.get('evidence_quality')
    actual_quality = row.get('evidence_quality')
    if not passed:
        reasons.append('reported_failure')
    if evidence['status'] != 'present':
        reasons.append(evidence['reason'])
    if required_quality is not None and actual_quality != required_quality:
        reasons.append('evidence_quality_mismatch')
    accepted = not reasons
    return {
        'status': 'passed' if accepted else ('incomplete' if not passed and not evidence.get('items') else 'rejected'),
        'passed': accepted,
        'evidence': evidence,
        'evidence_quality': actual_quality,
        'reasons': reasons,
    }


def _budget_dimension(name, spec, row):
    if not isinstance(row, dict):
        return {
            'status': 'incomplete',
            'passed': False,
            'reason': 'dimension_missing',
            'reasons': ['dimension_missing'],
        }
    evidence = _evidence(row.get('evidence'))
    limits = spec.get('limits', {})
    observed = {}
    reasons = []
    for metric, limit in limits.items():
        try:
            value = _finite(row.get(metric), f'{name}.{metric}')
        except ValueError as error:
            reasons.append(str(error))
            continue
        observed[metric] = value
        if value > _finite(limit, f'{name}.{metric}.limit'):
            reasons.append(f'{metric}_over_budget')
    if evidence['status'] != 'present':
        reasons.append(evidence['reason'])
    passed = not reasons and len(observed) == len(limits)
    if len(observed) != len(limits):
        passed = False
    return {
        'status': 'passed' if passed else ('incomplete' if len(observed) != len(limits) else 'rejected'),
        'passed': passed,
        'observed': observed,
        'limits': limits,
        'evidence': evidence,
        'reasons': reasons,
    }


def _dimensions(protocol, observation):
    result = {}
    for name in DIMENSIONS:
        spec = protocol['dimensions'][name]
        row = observation.get('dimensions', {}).get(name) if isinstance(
            observation.get('dimensions'), dict
        ) else None
        if spec['kind'] == 'delta':
            result[name] = _delta_dimension(name, spec, row)
        elif spec['kind'] == 'boolean':
            result[name] = _boolean_dimension(name, spec, row)
        else:
            result[name] = _budget_dimension(name, spec, row)
    return result


def _binding(protocol, observation, source_audit_path):
    source_audit_path = Path(source_audit_path).resolve()
    source_audit = verify_growth_manifest(source_audit_path)
    source_audit_sha256 = file_sha256(source_audit_path)
    claimed_audit = observation.get('source_audit_sha256')
    audit_bound = claimed_audit in (None, source_audit_sha256)
    candidate = _artifact(observation.get('candidate'), 'candidate')
    parent = _artifact(observation.get('parent'), 'parent')
    distinct = (
        candidate.get('bundle_sha256') is not None
        and parent.get('bundle_sha256') is not None
        and candidate.get('bundle_sha256') != parent.get('bundle_sha256')
    )
    return {
        'source_audit': {
            'path': str(source_audit_path),
            'sha256': source_audit_sha256,
            'claimed_sha256': claimed_audit,
            'status': 'verified' if audit_bound else 'rejected',
            'manifest_head_hash': source_audit['head_hash'],
        },
        'candidate': candidate,
        'parent': parent,
        'candidate_parent_distinct': distinct,
        'status': 'verified' if (
            audit_bound
            and candidate['status'] == 'verified'
            and parent['status'] == 'verified'
            and distinct
        ) else 'incomplete',
        'reasons': [
            reason for reason, condition in (
                ('source_audit_mismatch', not audit_bound),
                ('candidate_unverified', candidate['status'] != 'verified'),
                ('parent_unverified', parent['status'] != 'verified'),
                ('candidate_parent_not_distinct', not distinct),
            ) if condition
        ],
    }


def _native_ui(protocol, observation, binding, cases):
    policy = protocol.get('publication')
    if not isinstance(policy, dict) or policy.get('requires_native_ui_replay') is not True:
        return {'status': 'incomplete', 'reason': 'policy_missing'}
    if binding['status'] != 'verified' or cases['status'] != 'verified':
        return {'status': 'incomplete', 'reason': 'bindings_unverified'}
    ref = observation.get('native_ui')
    if not isinstance(ref, dict) or not _is_sha256(ref.get('sha256')):
        return {'status': 'incomplete', 'reason': 'replay_missing'}
    artifact = _artifact(ref, 'native_ui')
    if artifact['status'] != 'verified':
        return {'status': artifact['status'], 'reason': artifact.get('reason', 'artifact_invalid')}
    try:
        raw = Path(artifact['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != ref['sha256']:
            raise ValueError('UI replay changed')
        replay = json.loads(raw)
        if not isinstance(replay, dict):
            raise ValueError('Expected UI replay object')
        counts = verify_ui_replay(replay, binding['candidate']['bundle_sha256'], cases['splits'])
    except (ValueError, TypeError, KeyError, OSError, RecursionError):
        return {'status': 'rejected', 'reason': 'invalid_replay', 'artifact': artifact}
    return {'status': 'passed', 'counts': counts, 'artifact': artifact}


def build_growth_evaluation(protocol_path, observation_path, source_audit_path):
    protocol, protocol_path = load_protocol(protocol_path)
    observation, observation_path = _read_json(
        observation_path,
        'Growth evaluation observation',
    )
    binding = _binding(protocol, observation, source_audit_path)
    cases = _case_splits(protocol, observation)
    dimensions = _dimensions(protocol, observation)
    native_ui = _native_ui(protocol, observation, binding, cases)
    dimension_passed = all(row.get('passed') is True for row in dimensions.values())
    publish_ready = (
        binding['status'] == 'verified'
        and cases['status'] == 'verified'
        and dimension_passed
        and native_ui['status'] == 'passed'
    )
    reasons = list(binding['reasons'])
    if native_ui['status'] != 'passed':
        reasons.append('native_ui:' + native_ui['reason'])
    if cases['status'] != 'verified':
        reasons.append('case_binding_incomplete')
    reasons.extend(
        f'{name}:{reason}'
        for name, row in dimensions.items()
        for reason in row.get('reasons', ())
    )
    return {
        'format': FORMAT,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'protocol': {
            'path': str(protocol_path),
            'sha256': file_sha256(protocol_path),
        },
        'observation': {
            'path': str(observation_path),
            'sha256': file_sha256(observation_path),
        },
        'binding': binding,
        'cases': cases,
        'dimensions': dimensions,
        'native_ui': native_ui,
        'publish_ready': publish_ready,
        'status': 'publish_ready' if publish_ready else 'candidate_not_ready',
        'reasons': sorted(set(reasons)),
    }


def write_growth_evaluation(path, protocol_path, observation_path, source_audit_path):
    result = build_growth_evaluation(
        protocol_path,
        observation_path,
        source_audit_path,
    )
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        temporary.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return result


__all__ = [
    'DIMENSIONS',
    'FORMAT',
    'PROTOCOL_FORMAT',
    'CASE_SPLIT_FORMAT',
    'SPLITS',
    'artifact_bundle_sha256',
    'build_growth_evaluation',
    'file_sha256',
    'growth_case_digest',
    'load_protocol',
    'write_growth_evaluation',
]
