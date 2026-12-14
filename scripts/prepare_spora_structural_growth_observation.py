"""Normalize the existing structural-memory result into the growth protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spora.growth_evaluation import file_sha256


TEMPORAL_CHECKS = (
    'mei_current_answer',
    'ning_current_answer',
    'mei_past_answer',
    'ning_past_rejected',
    'mei_current_again_evidence',
    'ning_current_again_evidence',
    'omitted_entity_rejected',
    'omitted_relation_rejected',
)
NATURAL_CHECKS = (
    'mei_current_no_loop',
    'ning_current_no_loop',
    'mei_past_no_loop',
    'mei_current_low_repetition',
    'ning_current_low_repetition',
    'mei_past_low_repetition',
)


def resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def build_observation(
    result_path,
    growth_audit,
    *,
    candidate=None,
    parent=None,
    selector=None,
    candidate_journal=None,
    parent_journal=None,
):
    result_path = Path(result_path).resolve()
    result = json.loads(result_path.read_text(encoding='utf-8'))
    checks = result.get('checks', {})
    candidate_path = resolve_path(candidate or result['profile'])
    parent_path = resolve_path(parent or result['source_checkpoint'])
    status = result.get('status')
    journal_value = candidate_journal
    if journal_value is None:
        if candidate is None:
            journal_value = status.get('journal') if isinstance(status, dict) else None
        else:
            journal_value = str(candidate_path) + '.journal.jsonl'
    if not isinstance(journal_value, (str, Path)) or not str(journal_value):
        raise ValueError('Candidate structural journal is missing from the result')
    journal_path = resolve_path(journal_value)
    selector_path = resolve_path(selector) if selector else (
        ROOT
        / 'runs/research/deepseek-spora-structural-name-address-bridge-v3/selector.pt'
    )
    selector_component = {
        'name': 'structural_selector',
        'path': str(selector_path),
        'sha256': file_sha256(selector_path),
    }
    journal_component = {
        'name': 'structural_journal',
        'path': str(journal_path),
        'sha256': file_sha256(journal_path),
    }
    parent_components = [selector_component]
    parent_journal_path = None
    if parent_journal is not None:
        parent_journal_path = resolve_path(parent_journal)
        parent_components.append({
            'name': 'structural_journal',
            'path': str(parent_journal_path),
            'sha256': file_sha256(parent_journal_path),
        })
    temporal_passed = all(checks.get(name) is True for name in TEMPORAL_CHECKS)
    natural_machine_passed = all(checks.get(name) is True for name in NATURAL_CHECKS)
    return {
        'source_audit_sha256': file_sha256(growth_audit),
        'candidate': {
            'path': str(candidate_path),
            'sha256': file_sha256(candidate_path),
            'components': [selector_component, journal_component],
        },
        'parent': {
            'path': str(parent_path),
            'sha256': file_sha256(parent_path),
            'components': parent_components,
        },
        'cases': {},
        'dimensions': {
            'temporal_continuity': {
                'passed': temporal_passed,
                'evidence_quality': 'runtime_replay',
                'evidence': [str(result_path)],
                'checks': {name: checks.get(name) for name in TEMPORAL_CHECKS},
            },
            'natural_generation': {
                'passed': False,
                'evidence_quality': 'runtime_replay',
                'evidence': [str(result_path)],
                'machine_checks': {
                    name: checks.get(name) for name in NATURAL_CHECKS
                },
                'note': 'No independent semantic or human review was bound.',
            },
        },
        'normalization': {
            'source_result': str(result_path),
            'source_result_sha256': file_sha256(result_path),
            'source_format': result.get('format'),
            'source_passed': result.get('passed'),
            'source_seconds': result.get('seconds'),
            'candidate_journal': str(journal_path),
            'candidate_journal_sha256': journal_component['sha256'],
            'shared_selector': str(selector_path),
            'shared_selector_sha256': selector_component['sha256'],
            'parent_journal': (
                None if parent_journal_path is None else str(parent_journal_path)
            ),
            'parent_journal_sha256': (
                None if parent_journal_path is None
                else parent_components[-1]['sha256']
            ),
            'limitations': [
                'No independent held-out case manifests were bound.',
                'No baseline/candidate score pair was recorded.',
                'No cross-process recovery result was recorded.',
                'No peak memory or disk-growth measurement was recorded.',
                'No exact rollback replay was recorded.',
            ],
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--growth-audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--selector', type=Path)
    parser.add_argument('--candidate-journal', type=Path)
    parser.add_argument('--parent-journal', type=Path)
    args = parser.parse_args()
    observation = build_observation(
        args.result,
        args.growth_audit,
        candidate=args.candidate,
        parent=args.parent,
        selector=args.selector,
        candidate_journal=args.candidate_journal,
        parent_journal=args.parent_journal,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(observation, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'output': str(args.output.resolve()),
        'source_result': observation['normalization']['source_result'],
        'temporal_continuity': observation['dimensions']['temporal_continuity']['passed'],
        'natural_generation': observation['dimensions']['natural_generation']['passed'],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
