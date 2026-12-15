"""Run a paired, isolated structural-memory growth case suite."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'runs/open-base-deps'))

from spora.growth_evaluation import (
    file_sha256,
    growth_case_digest,
    write_growth_evaluation,
)
from spora.growth_audit import GrowthSource, verify_growth_manifest, write_growth_manifest
from spora.structural_journal import journal_path, load_journal


PARENT_PROFILE = ROOT / (
    'runs/research/deepseek-spora-structural-memory-chat-entity-time-matrix-v18-miss-context/profile.pt'
)
PARENT_JOURNAL = journal_path(PARENT_PROFILE)
SELECTOR = ROOT / 'runs/research/deepseek-spora-structural-name-address-bridge-v3/selector.pt'
CASE_DIR = ROOT / 'runs/research/spora-growth-case-splits-v3'
PROTOCOL = ROOT / 'configs/spora-growth-evaluation-v2.json'
GROWTH_AUDIT = ROOT / 'runs/research/spora-growth-audit-v1-20261214.json'
DEFAULT_OUTPUT = ROOT / 'runs/research/deepseek-spora-growth-structural-case-suite-v2-20261215'
PROBE_SETTINGS = {
    'max_new_tokens': 64,
    'provenance_mode': 'off',
    'record_experience': False,
    'structural_history_mode': 'none',
    'structural_evidence_position': 'after_question',
    'structural_evidence_copy': True,
    'structural_evidence_copy_target_mass': 0.20,
    'structural_evidence_copy_strength': 3.0,
}


def read_manifest(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    if value.get('format') != 'spora-growth-case-split-v1':
        raise ValueError(f'Unsupported case manifest: {path}')
    return value


def score_probe(probe, result, entity_key=None):
    expected = probe.get('expected_evidence')
    evidence = result.get('structural_evidence')
    if expected is None:
        evidence_ok = evidence is None
    else:
        evidence_ok = bool(
            isinstance(evidence, dict)
            and (entity_key is None or evidence.get('key') == entity_key)
            and evidence.get('relation_label') == expected.get('relation')
            and evidence.get('relation_temporal') == expected.get('temporal')
            and evidence.get('fact_text') == expected.get('fact_text')
        )
    answer = result.get('answer', '')
    answer_ok = None if expected is None else bool(answer and probe.get('required_answer_fragments')) and all(
        fragment in answer
        for fragment in probe.get('required_answer_fragments', ())
    )
    return {
        'evidence_ok': evidence_ok,
        'answer_ok': answer_ok,
        'passed': evidence_ok and (expected is None or answer_ok),
        'category': probe.get('category'),
    }


def probe_breakdown(rows):
    positive = [r for r in rows if r['expected_evidence'] is not None]
    selected = [r for r in positive if r['evidence_ok']]
    negative = [r for r in rows if r['expected_evidence'] is None]
    return {
        'positive_probes': len(positive),
        'correct_evidence': len(selected),
        'fragment_match_given_correct_evidence': sum(r['answer_ok'] for r in selected),
        'negative_probes': len(negative),
        'no_evidence_on_negative': sum(r['evidence_ok'] for r in negative),
        'negative_answer_semantics_scored': False,
    }


def mean_score(rows):
    if not rows:
        return None
    return sum(bool(row['passed']) for row in rows) / len(rows)


def p95(values):
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def _load_case_manifests(case_dir):
    manifests = []
    for split in ('development', 'heldout_new', 'heldout_regression', 'recovery'):
        path = Path(case_dir) / split / 'cases.json'
        manifests.append((path, read_manifest(path)))
    return manifests


def verify_inputs(args, manifests, bindings):
    from scripts.prepare_spora_growth_case_splits import _validate_cases
    from spora.growth_evaluation import load_protocol

    protocol, _ = load_protocol(args.protocol)
    source = Path(bindings['source']['path'])
    if (file_sha256(source) != bindings['source']['sha256']
            or file_sha256(args.protocol) != bindings['protocol']['sha256']):
        raise ValueError('Source or protocol changed after freezing')
    grouped, specs = _validate_cases(json.loads(source.read_text(encoding='utf-8'))['cases'], protocol)
    for path, manifest in manifests:
        split = path.parent.name
        binding = bindings['cases'][split]
        if (Path(binding['artifact']['path']).resolve() != path.resolve()
                or file_sha256(path) != binding['artifact']['sha256']
                or manifest['source_sha256'] != bindings['source']['sha256']
                or manifest['split'] != split or manifest['role'] != specs[split]['role']
                or manifest['sealed'] is not specs[split]['sealed']
                or manifest['cases'] != grouped[split] or binding['count'] != len(grouped[split])
                or growth_case_digest(grouped[split]) != binding['case_digest']):
            raise ValueError(f'Frozen suite mismatch: {split}')


def replay_checks(chat, profile):
    journal = load_journal(journal_path(profile), file_sha256(profile))
    checks = []
    for entry in journal['events']:
        event = entry['event']
        if event.get('kind') != 'structured_relation':
            raise ValueError('Unexpected event in relation suite')
        record = chat.read_structured_relation(event['entity'], event['relation'],
                                               as_of_revision=event['revision_after'])
        checks.append({'revision': event['revision_after'], 'passed': bool(record
                       and record['revision'] == event['revision_after']
                       and record['identity_text'] == event['identity_text']
                       and record['fact_text'] == event['fact_text'])})
    return checks


def _query_process(args):
    import gc
    import torch

    from scripts.deepseek_spora_runtime_chat import (
        attach_structural_selector,
        load_structural_free_chat,
    )

    started = time.perf_counter()
    chat = load_structural_free_chat(
        checkpoint=args.profile,
        device=args.device,
        journal=args.with_journal,
        chunked_relations=True,
    )
    attach_structural_selector(chat, args.selector, gain=16.0)
    load_seconds = time.perf_counter() - started
    if args.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    rows = []
    checks = replay_checks(chat, args.profile) if args.with_journal else []
    latencies = []
    for manifest_path in args.manifest:
        manifest = read_manifest(manifest_path)
        for case in manifest['cases']:
            for probe in case['payload']['probes']:
                chat.free_history.clear()
                probe_started = time.perf_counter()
                result = chat.free_answer_with_structured_memory(
                    probe['question'],
                    **PROBE_SETTINGS,
                )
                elapsed = time.perf_counter() - probe_started
                latencies.append(elapsed * 1000)
                rows.append({
                    'split': manifest['split'],
                    'case_id': case['case_id'],
                    'independence_group_id': case['independence_group_id'],
                    'probe_id': probe['probe_id'],
                    'question': probe['question'],
                    'expected_evidence': probe.get('expected_evidence'),
                    'required_answer_fragments': probe.get('required_answer_fragments', []),
                    'result': result,
                    'latency_ms': elapsed * 1000,
                    **score_probe(probe, result, case['payload']['entity_key']),
                })
                print(
                    args.condition,
                    manifest['split'],
                    probe['probe_id'],
                    rows[-1]['passed'],
                    flush=True,
                )

    peak_gpu_bytes = (
        torch.cuda.max_memory_allocated()
        if args.device == 'cuda'
        else 0
    )
    report = {
        'format': 'spora-growth-case-query-result-v1',
        'condition': args.condition,
        'revision_checks': checks,
        'settings': PROBE_SETTINGS,
        'selector_sha256': file_sha256(args.selector),
        'profile': str(Path(args.profile).resolve()),
        'profile_sha256': file_sha256(args.profile),
        'journal_enabled': args.with_journal,
        'journal_path': (
            str(journal_path(args.profile).resolve())
            if args.with_journal else None
        ),
        'journal_sha256': (
            file_sha256(journal_path(args.profile))
            if args.with_journal else None
        ),
        'device': args.device,
        'load_seconds': load_seconds,
        'latency_p95_ms': p95(latencies),
        'peak_gpu_bytes': peak_gpu_bytes,
        'rows': rows,
        'summary': {
            'rows': len(rows),
            'passed': sum(row['passed'] for row in rows),
            'score': mean_score(rows),
            'breakdown': probe_breakdown(rows),
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    del chat
    gc.collect()
    if args.device == 'cuda':
        torch.cuda.empty_cache()
    print(json.dumps(report['summary'], ensure_ascii=False, sort_keys=True))


def _run_child(profile, selector, manifests, output, device, condition, with_journal):
    command = [
        sys.executable,
        '-B',
        str(Path(__file__).resolve()),
        '--query-only',
        '--profile', str(profile),
        '--selector', str(selector),
        '--output', str(output),
        '--device', device,
        '--condition', condition,
    ]
    if with_journal:
        command.append('--with-journal')
    for manifest in manifests:
        command.extend(('--manifest', str(manifest)))
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env={**os.environ, 'PYTHONUTF8': '1'},
        check=True,
    )
    return json.loads(Path(output).read_text(encoding='utf-8'))


def _attach_components(primary, selector, journal):
    return {
        'path': str(Path(primary).resolve()),
        'sha256': file_sha256(primary),
        'components': [
            {'name': 'structural_selector', 'path': str(Path(selector).resolve()),
             'sha256': file_sha256(selector)},
            {'name': 'structural_journal', 'path': str(Path(journal).resolve()),
             'sha256': file_sha256(journal)},
        ],
    }


def _metrics(parent_rows, candidate_rows, candidate_profile, parent_profile,
             candidate_journal, parent_journal, output_dir):
    parent_index = {
        (row['case_id'], row['probe_id']): row for row in parent_rows['rows']
    }
    candidate_index = {
        (row['case_id'], row['probe_id']): row for row in candidate_rows['rows']
    }
    if set(parent_index) != set(candidate_index):
        raise ValueError('Parent and candidate query sets differ')

    new_probe_ids = {
        (row['case_id'], row['probe_id'])
        for row in candidate_rows['rows'] if row['split'] == 'heldout_new' and row['expected_evidence'] is not None
    }
    old_probe_ids = {
        (row['case_id'], row['probe_id'])
        for row in candidate_rows['rows'] if row['category'] == 'old_capability'
    }
    temporal_ids = {
        key for key, row in candidate_index.items()
        if row['expected_evidence'] is not None
    }
    recovery_ids = {
        key for key, row in candidate_index.items() if row['split'] == 'recovery'
    }

    def score(index, keys):
        if not keys:
            raise ValueError('Missing scored probes')
        return sum(index[key]['passed'] for key in keys) / len(keys)

    return {
        'new_capability': {
            'baseline': score(parent_index, new_probe_ids),
            'candidate': score(candidate_index, new_probe_ids),
            'evidence': [str(Path(output_dir, 'parent-answers.json').resolve()),
                         str(Path(output_dir, 'candidate-answers.json').resolve())],
            'scope': 'new exposure retention on pre-enrolled entities; not open-world entity generalization',
        },
        'old_capability': {
            'baseline': score(parent_index, old_probe_ids),
            'candidate': score(candidate_index, old_probe_ids),
            'evidence': [str(Path(output_dir, 'parent-answers.json').resolve()),
                         str(Path(output_dir, 'candidate-answers.json').resolve())],
            'scope': 'unchanged v18 drink-memory facts on 小梅',
        },
        'temporal_continuity': {
            'passed': bool(temporal_ids) and all(
                candidate_index[key]['passed'] for key in temporal_ids
            ),
            'evidence_quality': 'runtime_replay',
            'evidence': [str(Path(output_dir, 'candidate-answers.json').resolve())],
        },
        'natural_generation': {
            'passed': False,
            'evidence_quality': 'runtime_replay',
            'evidence': [str(Path(output_dir, 'candidate-answers.json').resolve())],
            'note': 'No independent human or semantic review is bound.',
        },
        'recovery': {
            'passed': bool(recovery_ids and candidate_rows['revision_checks']) and all(
                row['passed'] for row in candidate_rows['revision_checks']
            ) and all(candidate_index[key]['evidence_ok'] for key in recovery_ids),
            'evidence_quality': 'runtime_replay',
            'evidence': [str(Path(output_dir, 'candidate-answers.json').resolve())],
        },
        'cost': {
            'latency_p95_ms': max(
                parent_rows['latency_p95_ms'], candidate_rows['latency_p95_ms']
            ),
            'peak_gpu_bytes': max(
                parent_rows['peak_gpu_bytes'], candidate_rows['peak_gpu_bytes']
            ),
            'disk_growth_bytes': (
                Path(candidate_profile).stat().st_size
                + Path(candidate_journal).stat().st_size
            ),
            'evidence': [str(Path(output_dir, 'parent-answers.json').resolve()),
                         str(Path(output_dir, 'candidate-answers.json').resolve())],
        },
        'rollback': {
            'passed': False,
            'evidence_quality': 'exact_artifact',
            'evidence': [str(Path(output_dir, 'parent-answers.json').resolve())],
            'note': 'Parent artifacts remained unchanged; a restore-and-replay transaction was not performed.',
        },
    }


def run_trial(args):
    from scripts.deepseek_spora_runtime_chat import (
        attach_structural_selector,
        load_structural_free_chat,
        prepare_structural_profile,
        structural_profile_status,
    )

    output_dir = Path(args.output).resolve()
    if output_dir.exists():
        raise FileExistsError(output_dir)
    required = (args.parent_profile, args.parent_journal, args.selector,
                args.growth_audit, args.protocol)
    if any(not Path(path).is_file() for path in required):
        raise FileNotFoundError('A bound parent, selector, protocol or audit file is missing')

    manifests = _load_case_manifests(args.case_dir)
    binding_path = Path(args.case_dir) / 'bindings.json'
    bindings = json.loads(binding_path.read_text(encoding='utf-8'))
    verify_inputs(args, manifests, bindings)
    verify_growth_manifest(args.growth_audit)
    if file_sha256(args.parent_profile) != '0efc4a94d9aebf198fcb0098c7b9bbaca2f968feab452d1b75f4133303487d83':
        raise ValueError('This case source is pinned to the v18 parent profile')
    if file_sha256(args.parent_journal) != 'fd736e4c77e22cce2d1069ed41f250753b75e75899ed93fa8eb1485faefb9f37':
        raise ValueError('This case source is pinned to the v18 parent journal')
    if file_sha256(args.selector) != '95cd5c1ead6c9ea966adf255c59bd7e432984de6c05e646967b650bd37ba15da':
        raise ValueError('Unexpected selector')

    output_dir.mkdir(parents=True)
    candidate_profile = output_dir / 'profile.pt'
    candidate_journal = journal_path(candidate_profile)
    parent_hashes_before = {
        'profile': file_sha256(args.parent_profile),
        'journal': file_sha256(args.parent_journal),
        'selector': file_sha256(args.selector),
    }
    prepare_structural_profile(args.parent_profile, candidate_profile)
    shutil.copy2(args.parent_journal, candidate_journal)
    parent_copy = output_dir / 'parent.pt'
    prepare_structural_profile(args.parent_profile, parent_copy)
    shutil.copy2(args.parent_journal, journal_path(parent_copy))

    write_started = time.perf_counter()
    chat = load_structural_free_chat(
        checkpoint=candidate_profile,
        device=args.device,
        journal=True,
        chunked_relations=True,
    )
    attach_structural_selector(chat, args.selector, gain=16.0)
    writes = []
    for manifest_path, manifest in manifests:
        for case in manifest['cases']:
            payload = case['payload']
            for event_index, exposure in enumerate(payload['exposures'], 1):
                event = chat.observe_structured_relation(
                    payload['entity_key'],
                    exposure['relation'],
                    payload['identity'],
                    exposure['fact_text'],
                    query_text=exposure['query_text'],
                    replace_existing=exposure['replace_existing'],
                    retain_previous=exposure['retain_previous'],
                )
                writes.append({
                    'split': manifest['split'],
                    'case_id': case['case_id'],
                    'event_index': event_index,
                    'source_utterance': exposure['source_utterance'],
                    'write_result': event,
                })
                print(case['case_id'], event_index, event['action'], flush=True)
                if event.get('action') != 'structured_text_written':
                    (output_dir / 'failed-writes.json').write_text(json.dumps(writes, ensure_ascii=False), encoding='utf-8')
                    raise ValueError(f"Candidate memory write failed for {case['case_id']}: {event}")
    write_seconds = time.perf_counter() - write_started
    profile_status = structural_profile_status(chat)
    del chat
    import gc
    import torch
    gc.collect()
    if args.device == 'cuda':
        torch.cuda.empty_cache()

    manifest_paths = [path for path, _ in manifests]
    candidate_audit = output_dir / 'candidate-audit.json'
    write_growth_manifest(candidate_audit, [GrowthSource('synthetic_trial', 'structural_journal', candidate_journal, candidate_profile)])
    parent_answers_path = output_dir / 'parent-answers.json'
    candidate_answers_path = output_dir / 'candidate-answers.json'
    candidate_answers = _run_child(
        candidate_profile, args.selector, manifest_paths,
        candidate_answers_path, args.device, 'candidate', True,
    )
    parent_answers = _run_child(
        parent_copy, args.selector, manifest_paths,
        parent_answers_path, args.device, 'parent', True,
    )
    parent_hashes_after = {
        'profile': file_sha256(args.parent_profile),
        'journal': file_sha256(args.parent_journal),
        'selector': file_sha256(args.selector),
    }
    verify_inputs(args, _load_case_manifests(args.case_dir), bindings)
    if (parent_answers['journal_sha256'] != parent_hashes_before['journal']
            or candidate_answers['journal_sha256'] != profile_status['journal_sha256']
            or len(candidate_answers['revision_checks']) != len(writes) + 3):
        raise ValueError('Unexpected journal replay')
    if parent_hashes_before != parent_hashes_after:
        raise ValueError('A protected parent or shared component changed during trial')

    (output_dir / 'writes.json').write_text(
        json.dumps({
            'format': 'spora-growth-case-writes-v1',
            'mode': 'synthetic_explicit_structured_ingestion',
            'source_sha256': bindings['source']['sha256'],
            'parent_hashes': parent_hashes_before,
            'candidate_profile_sha256': file_sha256(candidate_profile),
            'candidate_journal_sha256': file_sha256(candidate_journal),
            'write_seconds': write_seconds,
            'profile_status': profile_status,
            'writes': writes,
            'limitations': [
                'Source utterances are not parsed by the model; structured facts are supplied directly to the write API.',
                'Synthetic benchmark experiences are not real user feedback or personal experiences.',
                'No model parameters were trained or changed.',
            ],
        }, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    dimensions = _metrics(
        parent_answers,
        candidate_answers,
        candidate_profile,
        args.parent_profile,
        candidate_journal,
        args.parent_journal,
        output_dir,
    )
    observation = {
        'source_audit_sha256': file_sha256(candidate_audit),
        'answer_sha256': {'parent': file_sha256(parent_answers_path),
                          'candidate': file_sha256(candidate_answers_path)},
        'parent': _attach_components(
            args.parent_profile, args.selector, args.parent_journal
        ),
        'candidate': _attach_components(
            candidate_profile, args.selector, candidate_journal
        ),
        'cases': bindings['cases'],
        'dimensions': dimensions,
        'normalization': {
            'case_source_sha256': bindings['source']['sha256'],
            'parent_audit_sha256': file_sha256(args.growth_audit),
            'parent_hashes_before': parent_hashes_before,
            'parent_hashes_after': parent_hashes_after,
            'candidate_write_seconds': write_seconds,
            'candidate_query_load_seconds': candidate_answers['load_seconds'],
            'parent_query_load_seconds': parent_answers['load_seconds'],
            'synthetic_experience_ingestion': True,
            'limitations': bindings.get('limitations', []),
        },
    }
    observation_path = output_dir / 'observation.json'
    observation_path.write_text(
        json.dumps(observation, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    evaluation = write_growth_evaluation(
        output_dir / 'evaluation.json',
        args.protocol,
        observation_path,
        candidate_audit,
    )
    print(json.dumps({
        'output': str(output_dir),
        'status': evaluation['status'],
        'publish_ready': evaluation['publish_ready'],
        'dimensions': {
            name: row.get('passed', row.get('delta'))
            for name, row in evaluation['dimensions'].items()
        },
        'case_binding': evaluation['cases']['status'],
    }, ensure_ascii=False, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query-only', action='store_true')
    parser.add_argument('--profile', type=Path)
    parser.add_argument('--with-journal', action='store_true')
    parser.add_argument('--manifest', action='append', type=Path, default=[])
    parser.add_argument('--selector', type=Path, default=SELECTOR)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--condition', choices=('parent', 'candidate'), default='candidate')
    parser.add_argument('--parent-profile', type=Path, default=PARENT_PROFILE)
    parser.add_argument('--parent-journal', type=Path, default=PARENT_JOURNAL)
    parser.add_argument('--case-dir', type=Path, default=CASE_DIR)
    parser.add_argument('--protocol', type=Path, default=PROTOCOL)
    parser.add_argument('--growth-audit', type=Path, default=GROWTH_AUDIT)
    args = parser.parse_args()
    if args.query_only:
        if args.profile is None or not args.manifest:
            parser.error('--query-only requires --profile and at least one --manifest')
        _query_process(args)
    else:
        run_trial(args)


if __name__ == '__main__':
    main()
