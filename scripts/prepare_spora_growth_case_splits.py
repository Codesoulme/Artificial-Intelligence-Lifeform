"""Freeze provenance-bound case split manifests for the SPORA growth gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spora.growth_evaluation import (
    CASE_SPLIT_FORMAT,
    SPLITS,
    file_sha256,
    growth_case_digest,
    load_protocol,
)
from spora.structural_entities import KEYS, NAMES


SOURCE = ROOT / 'data/spora-growth-case-source-v1.json'
PROTOCOL = ROOT / 'configs/spora-growth-evaluation-v2.json'
DEFAULT_OUTPUT = ROOT / 'runs/research/spora-growth-case-splits-v3'


def _read_source(path):
    try:
        source = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError('Growth case source is unreadable') from error
    if source.get('format') != 'spora-growth-case-source-v1':
        raise ValueError('Unsupported growth case source')
    cases = source.get('cases')
    if not isinstance(cases, list) or not cases:
        raise ValueError('Growth case source must contain cases')
    return source, cases


def _validate_cases(cases, protocol):
    split_specs = {row['name']: row for row in protocol['splits']}
    known_entities = dict(zip(NAMES, KEYS, strict=True))
    case_ids = set()
    group_splits = {}
    payload_digests = {}
    prompts = {}
    grouped = {name: [] for name in SPLITS}

    for case in cases:
        if not isinstance(case, dict):
            raise ValueError('Growth case must be an object')
        case_id = case.get('case_id')
        split = case.get('split')
        group_id = case.get('independence_group_id')
        payload = case.get('payload')
        if not isinstance(case_id, str) or not case_id.strip() or case_id in case_ids:
            raise ValueError('Growth case ID is missing or duplicated')
        case_ids.add(case_id)
        if split not in split_specs:
            raise ValueError(f'Unsupported growth case split: {split}')
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError('Growth case independence group is missing')
        previous_split = group_splits.get(group_id)
        if previous_split is not None and previous_split != split:
            raise ValueError('Independence group crosses evaluation splits')
        group_splits[group_id] = split
        if not isinstance(payload, dict) or not payload:
            raise ValueError('Growth case payload must be a nonempty object')
        identity = payload.get('identity')
        if identity not in known_entities or payload.get('entity_key') != known_entities[identity]:
            raise ValueError('Growth case entity is not bound to its enrolled key')
        exposures = payload.get('exposures')
        probes = payload.get('probes')
        if not isinstance(exposures, list) or not exposures:
            raise ValueError('Growth case has no exposure events')
        if not isinstance(probes, list) or not probes:
            raise ValueError('Growth case has no evaluation probes')
        for exposure in exposures:
            if not isinstance(exposure, dict):
                raise ValueError('Growth case exposure must be an object')
            if (exposure.get('relation') not in {'drink_preference', 'residence', 'occupation', 'age'}
                    or not isinstance(exposure.get('fact_text'), str)
                    or not exposure['fact_text'].strip()
                    or not isinstance(exposure.get('source_utterance'), str)
                    or not exposure['source_utterance'].strip()
                    or not isinstance(exposure.get('query_text'), str)
                    or not exposure['query_text'].strip()
                    or type(exposure.get('replace_existing')) is not bool
                    or type(exposure.get('retain_previous')) is not bool):
                raise ValueError('Growth case exposure fields are invalid')
        local_probe_ids = set()
        for probe in probes:
            if not isinstance(probe, dict):
                raise ValueError('Growth case probe must be an object')
            probe_id = probe.get('probe_id')
            question = probe.get('question')
            expected = probe.get('expected_evidence')
            if (not isinstance(probe_id, str) or not probe_id.strip()
                    or probe_id in local_probe_ids
                    or not isinstance(question, str) or not question.strip()
                    or not isinstance(probe.get('required_answer_fragments'), list)
                    or (expected is not None and not isinstance(expected, dict))):
                raise ValueError('Growth case probe fields are invalid')
            local_probe_ids.add(probe_id)
            previous = prompts.get(question)
            if previous is not None and previous != split:
                raise ValueError('Exact probe text crosses evaluation splits')
            prompts[question] = split

        try:
            payload_digest = growth_case_digest([payload])
        except (TypeError, ValueError) as error:
            raise ValueError('Growth case payload is not canonical JSON') from error
        previous = payload_digests.get(payload_digest)
        if previous is not None and previous != split:
            raise ValueError('Identical case payload crosses evaluation splits')
        payload_digests[payload_digest] = split
        grouped[split].append(case)

    if any(not grouped[name] for name in SPLITS):
        raise ValueError('Each protocol split must have at least one case')
    return grouped, split_specs


def prepare_case_splits(source_path, protocol_path, output_dir):
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(output_dir)
    protocol, protocol_path = load_protocol(protocol_path)
    source, cases = _read_source(source_path)
    grouped, split_specs = _validate_cases(cases, protocol)
    source_path = Path(source_path).resolve()
    source_sha256 = file_sha256(source_path)
    output_dir.mkdir(parents=False)

    bindings = {
        'format': 'spora-growth-case-bindings-v1',
        'source': {'path': str(source_path), 'sha256': source_sha256},
        'protocol': {'path': str(protocol_path), 'sha256': file_sha256(protocol_path)},
        'scope': source.get('scope'),
        'limitations': source.get('limitations', []),
        'cases': {},
    }
    for split in SPLITS:
        spec = split_specs[split]
        manifest = {
            'format': CASE_SPLIT_FORMAT,
            'split': split,
            'role': spec['role'],
            'sealed': spec['sealed'],
            'source_sha256': source_sha256,
            'cases': grouped[split],
        }
        split_dir = output_dir / split
        split_dir.mkdir()
        artifact = split_dir / 'cases.json'
        artifact.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        bindings['cases'][split] = {
            'count': len(grouped[split]),
            'case_digest': growth_case_digest(grouped[split]),
            'artifact': {'path': str(artifact), 'sha256': file_sha256(artifact)},
        }

    binding_path = output_dir / 'bindings.json'
    binding_path.write_text(
        json.dumps(bindings, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    return bindings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--protocol', type=Path, default=PROTOCOL)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = prepare_case_splits(args.source, args.protocol, args.output)
    print(json.dumps({
        'output': str(args.output.resolve()),
        'split_counts': {name: row['count'] for name, row in result['cases'].items()},
        'source_sha256': result['source']['sha256'],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
