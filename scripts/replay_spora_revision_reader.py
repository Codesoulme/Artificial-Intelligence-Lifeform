"""Reopen one frozen development rotation and compare free answers with matched settings."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_spora_revision_dev import FROZEN, PARENT_PROFILE, SELECTOR, SOURCE, verify
from scripts.run_spora_growth_structural_case_suite import PROBE_SETTINGS, file_sha256, journal_path, p95, replay_checks
from scripts.prepare_spora_growth_blind import anonymize, write_review
from spora.structural_journal import load_journal


def selection(rotation):
    # Alternate wording by subject, with one negative per subject. No selection on outcomes.
    seen = {}
    rows = []
    for row in rotation['rows']:
        category = row['category']
        i = seen.get(category, 0)
        seen[category] = i + 1
        if category in ('current', 'first', 'middle', 'previous') and i % 2 == (i // 2) % 2:
            rows.append(row)
        elif (i, category) in ((0, 'missing_version'), (1, 'conflict'), (2, 'undated'), (3, 'other_relation')):
            rows.append(row)
    if len(rows) != 20 or sum(row['expected'] is not None for row in rows) != 16:
        raise ValueError('Incomplete development sample')
    return rows


def export_review(trial, output):
    verify()
    report = json.loads((output / 'result.json').read_text(encoding='utf-8'))
    rotation = trial / 'rotation-0.json'
    answers = output / 'answers.jsonl'
    profile = output / 'isolated.pt'
    history = load_journal(journal_path(profile), file_sha256(profile))
    if (file_sha256(answers) != report['answers_sha256'] or file_sha256(profile) != FROZEN[PARENT_PROFILE]
            or history['digest'] != report['journal_sha256'] or file_sha256(rotation) != report['rotation_sha256']):
        raise ValueError('Review inputs changed')
    source = json.loads(rotation.read_text(encoding='utf-8'))
    if source['journal_sha256'] != history['digest']:
        raise ValueError('Rotation and review disagree')
    people = json.loads(SOURCE.read_text(encoding='utf-8'))['people']
    by_arm = {arm: {} for arm in report.get('arms', ['baseline', 'candidate'])}
    expected = {}
    for i, (line, row) in enumerate(zip(answers.read_text(encoding='utf-8').splitlines(), selection(source), strict=True)):
        result = json.loads(line)
        owners = [k for k, name in people if name in row['question']]
        if len(owners) != 1 or any(result[k] != row[k] for k in ('question', 'expected', 'category')):
            raise ValueError('Review prompt mismatch')
        key = (row['category'], i)
        expected[key] = ({'entity_key': owners[0]}, row)
        for arm in by_arm:
            by_arm[arm][key] = result[arm]
    pairs, mapping = anonymize(expected, by_arm, [r['event'] for r in history['events']])
    write_review(output / 'review', {k: report[k] for k in ('rotation_sha256', 'answers_sha256', 'journal_sha256')},
                 pairs, mapping)


def run(trial, output, *, compact=False):
    import torch
    from scripts.deepseek_spora_runtime_chat import load_structural_free_chat, attach_structural_selector

    verify()
    script_digest = file_sha256(__file__)
    report = json.loads((trial / 'result.json').read_text(encoding='utf-8'))
    path = trial / 'rotation-0.pt'
    source = trial / 'rotation-0.json'
    if (file_sha256(path) != FROZEN[PARENT_PROFILE] or file_sha256(source) != report['rotations'][0]
            or file_sha256(trial / 'frozen.json') != FROZEN[SOURCE] or not report['summary']['selection_gate']):
        raise ValueError('Invalid rotation inputs')
    rotation = json.loads(source.read_text(encoding='utf-8'))
    rows = selection(rotation)
    output.mkdir(exist_ok=False)
    profile = output / 'isolated.pt'
    shutil.copyfile(path, profile)
    shutil.copyfile(journal_path(path), journal_path(profile))
    if file_sha256(journal_path(profile)) != rotation['journal_sha256']:
        raise ValueError('Rotation journal mismatch')
    torch.set_num_threads(2)
    chat = load_structural_free_chat(checkpoint=profile, journal=True, chunked_relations=True)
    attach_structural_selector(chat, SELECTOR, gain=16.0)
    chat._frozen_structured_codec = chat._structured_codec()
    checks = replay_checks(chat, profile)
    if len(checks) != 15 or not all(check['passed'] for check in checks):
        raise ValueError('Revision replay failed')
    torch.cuda.reset_peak_memory_stats()
    arms = ('candidate', 'compact') if compact else ('baseline', 'candidate')
    results = []
    with (output / 'answers.jsonl').open('x', encoding='utf-8') as stream:
        for i, row in enumerate(rows):
            expected = row['expected']
            record = {k: row[k] for k in ('question', 'category', 'expected')}
            for arm in (arms if i % 2 == 0 else arms[::-1]):
                chat.free_history.clear()
                start = time.perf_counter()
                result = chat.free_answer_with_structured_memory(row['question'], revision_lookup=arm != 'baseline',
                                                                compact_revision=arm == 'compact', **PROBE_SETTINGS)
                ms = 1000 * (time.perf_counter() - start)
                observed = result['structural_evidence']
                if arm == 'compact' and observed:
                    observed = {k: v for k, v in observed.items() if k != 'revision_context'}
                if observed != row['candidate' if arm == 'compact' else arm]['evidence']:
                    raise ValueError('Reopened evidence differs from selection run')
                exact = None if expected is None else expected['fact_text'].removeprefix('住在') in result['answer']
                record[arm] = {'result': result, 'address_substring': exact, 'elapsed_ms': ms}
            results.append(record)
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stream.flush()
            print(i + 1, row['category'], [record[a]['address_substring'] for a in arms], flush=True)
    verify()
    if file_sha256(profile) != FROZEN[PARENT_PROFILE] or file_sha256(journal_path(profile)) != rotation['journal_sha256']:
        raise ValueError('Read-only generation changed its input')
    summary = {arm: {'address_substring': sum(r[arm]['address_substring'] is True for r in results),
                     'p95_ms': p95([r[arm]['elapsed_ms'] for r in results])} for arm in arms}
    payload = {'scope': 'synthetic_development_only', 'publishable': False, 'settings': PROBE_SETTINGS, 'arms': arms,
               'runtime_sha256': file_sha256(ROOT / 'scripts/deepseek_spora_runtime_chat.py'),
               'lookup_sha256': file_sha256(ROOT / 'spora/research_structured_revision.py'),
               'rotation_sha256': file_sha256(source), 'journal_sha256': rotation['journal_sha256'],
               'answers_sha256': file_sha256(output / 'answers.jsonl'), 'script_sha256': script_digest,
               'replay': checks, 'peak_gpu_bytes': torch.cuda.max_memory_allocated(), 'summary': summary}
    (output / 'result.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--compact', action='store_true')
    parser.add_argument('--review-only', action='store_true')
    args = parser.parse_args()
    if not args.review_only:
        run(args.trial.resolve(), args.output.resolve(), compact=args.compact)
    export_review(args.trial.resolve(), args.output.resolve())
