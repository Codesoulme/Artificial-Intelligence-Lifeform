"""Restore a journal-only candidate to its verified parent in a new sandbox."""

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.prepare_spora_growth_blind import load_trial, validate_probes
from scripts.run_spora_growth_structural_case_suite import _run_child, probe_breakdown
from spora.growth_evaluation import build_growth_evaluation, file_sha256, write_growth_evaluation
from spora.structural_journal import journal_path, load_journal


def restore_copy(candidate, parent, target):
    digest = file_sha256(candidate)
    if file_sha256(parent) != digest:
        raise ValueError('Only journal changes are supported')
    before = load_journal(journal_path(candidate), digest)
    after = load_journal(journal_path(parent), digest)
    n = after['event_count']
    if n >= before['event_count'] or before['events'][:n] != after['events']:
        raise ValueError('Expected a strict parent history prefix')
    target.parent.mkdir(exist_ok=False)
    shutil.copyfile(candidate, target)
    journal = journal_path(target)
    shutil.copyfile(journal_path(candidate), journal)
    staged = target.with_suffix('.restore')
    shutil.copyfile(journal_path(parent), staged)
    if (file_sha256(target) != digest or file_sha256(journal) != before['digest']
            or file_sha256(staged) != after['digest']):
        raise ValueError('Copy changed before restore')
    staged.replace(journal)
    if load_journal(journal, digest)['digest'] != after['digest']:
        raise ValueError('Restored journal mismatch')
    return {'before': before['digest'], 'after': after['digest'],
            'removed_events': before['event_count'] - n, 'remaining_events': n}


def compare(parent, restored):
    if parent['condition'] != 'parent' or restored['condition'] != 'parent':
        raise ValueError('Expected parent condition')
    for key in ('profile_sha256', 'journal_sha256', 'selector_sha256', 'settings',
                'device', 'revision_checks', 'journal_enabled'):
        if not parent.get(key) or parent[key] != restored.get(key):
            raise ValueError(f'Restored state mismatch: {key}')
    if not parent['rows'] or not all(c['passed'] for c in restored['revision_checks']):
        raise ValueError('Incomplete parent replay')
    return [a['case_id'] + ':' + a['probe_id']
            for a, b in zip(parent['rows'], restored['rows'], strict=True)
            if any(a[field] != b[field] for field in ('case_id', 'probe_id', 'question', 'result'))]


def run(trial):
    def read(path):
        return json.loads(path.read_text(encoding='utf-8'))

    original = read(trial / 'evaluation.json')
    source = trial / 'observation.json'
    protocol = original['protocol']['path']
    audit = trial / 'candidate-audit.json'
    for artifact, path in [(original['observation'], source), (original['protocol'], protocol),
                           (original['binding']['source_audit'], audit)]:
        if file_sha256(path) != artifact['sha256']:
            raise ValueError('Evaluation input changed')
    verified = build_growth_evaluation(protocol, source, audit)
    if any(verified[k]['status'] != 'verified' for k in ('cases', 'binding')):
        raise ValueError('Invalid trial bindings')
    observation = read(source)
    runs, cases, histories, inputs = load_trial(trial, observation)
    parent = runs['parent']
    validate_probes(parent, runs['candidate'], cases)
    revisions = [entry['event']['revision_after'] for entry in histories['parent']]
    if [c['revision'] for c in parent['revision_checks']] != revisions:
        raise ValueError('Incomplete parent revisions')
    parts = {c['name']: c for c in observation['parent']['components']}
    selector = parts['structural_selector']['path']
    out = trial / 'rollback'
    target = out / 'isolated.pt'
    parent_path = Path(observation['parent']['path'])
    candidate_path = Path(observation['candidate']['path'])
    for arm, path in [('candidate', candidate_path), ('parent', parent_path)]:
        bound = {c['name']: c['sha256'] for c in observation[arm]['components']}
        if (bound['structural_journal'] != file_sha256(journal_path(path))
                or bound['structural_selector'] != file_sha256(selector)):
            raise ValueError('Mismatched runtime components')
    report = restore_copy(candidate_path, parent_path, target)
    manifests = [row['artifact']['path'] for row in observation['cases'].values()]
    replay = _run_child(target, selector, manifests, out / 'answers.json', parent['device'], 'parent', True)
    mismatches = compare(parent, replay)
    report.update(mismatches=mismatches, probes=len(replay['rows']), passed=not mismatches,
                  parent_answers_sha256=inputs['parent'], candidate_answers_sha256=inputs['candidate'],
                  breakdown={arm: probe_breakdown(run['rows']) for arm, run in runs.items()},
                  restored_answers_sha256=file_sha256(out / 'answers.json'))
    evidence = out / 'result.json'
    evidence.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    observation['dimensions']['rollback'] = {'passed': not mismatches,
        'evidence_quality': 'exact_artifact', 'evidence': [str(evidence.resolve())]}
    updated = out / 'observation.json'
    updated.write_text(json.dumps(observation, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    result = write_growth_evaluation(out / 'evaluation.json', protocol, updated, audit)
    print(result['status'], report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    run(parser.parse_args().trial.resolve())
