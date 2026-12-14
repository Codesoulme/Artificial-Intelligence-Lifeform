"""Read-only journal replay, write controls and development-only evidence layout trials."""

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_spora_revision_pairs import (
    CASES, FROZEN, PARENT_PROFILE, PROBE_SETTINGS, SPLITS, bindings, evaluate_read, exposures,
    file_sha256, journal_path, lexical, load_chat, load_journal, probes, read, replay_checks, save,
)
from scripts.run_spora_growth_structural_case_suite import p95


def replay(trial, split, manifest):
    path = trial / f'{split}.pt'
    journal = journal_path(path)
    if file_sha256(path) != FROZEN[PARENT_PROFILE] or file_sha256(journal) != manifest['journals'][split]:
        raise ValueError('Unexpected profile')
    history = load_journal(journal, FROZEN[PARENT_PROFILE])
    events = [r['event'] for r in history['events']]
    expected = list(exposures(read(CASES)[split]))
    if [(e['entity'], e['relation'], e['identity_text'], e['fact_text'], e['replace_existing'])
            for e in events[3:]] != expected:
        raise ValueError('Unexpected facts')
    if not all(e.get('novelty_basis') == 'fact_content_v1' and e['minimum_write_strength'] == .2
               for e in events[3:]):
        raise ValueError('Unexpected novelty policy')
    chat = load_chat(path)
    checks = replay_checks(chat, path)
    if len(checks) != 15 or not all(c['passed'] for c in checks):
        raise ValueError('Incomplete replay')
    controls = []
    for key, name, homes, jobs in read(CASES)[split]['people']:
        for field, current, different in [('residence', '住在' + homes[-1], '住在' + homes[0]),
                                          ('occupation', '职业是' + jobs[-1], '职业是' + jobs[0])]:
            for identity, fact, replace, reason in [(name, current, True, 'below_threshold'),
                    (name, different, False, 'replacement_requires_explicit_intent'),
                    ('新名', different, True, 'identity_mismatch')]:
                candidate, decision = chat._candidate_structured_text(key, identity, fact, relation=field,
                    replace_existing=replace, retain_previous=replace, fact_novelty=True)
                actual = decision.get('reason')
                if not actual and decision.get('gate', {}).get('write') is False:
                    actual = 'below_threshold'
                if candidate is not None or actual != reason:
                    raise ValueError(f'Incorrect control decision: {decision}')
                controls.append({'key': key, 'relation': field, 'reason': actual})
    if file_sha256(journal) != history['digest'] or chat.state.structured_text.revision != 15:
        raise ValueError('Write audit mutated its inputs')
    print(split, 'replayed', len(checks), 'controls', len(controls), flush=True)
    return chat, events, {'journal_sha256': history['digest'], 'revisions': checks, 'controls': controls}


def run(trial, split, layout):
    manifest = read(trial / 'manifest.json')
    if manifest['inputs'] != bindings():
        raise ValueError('Writer inputs changed')
    if layout and split != 'development':
        raise ValueError('Reader diagnosis is development-only')
    target = trial / (split + ('-layout' if layout else '-replay'))
    target.mkdir(exist_ok=False)
    digest = file_sha256(__file__)
    chat, events, audit = replay(trial, split, manifest)
    audit.update(script_sha256=digest, publishable=False, split=split)
    save(target / 'audit.json', audit)
    if not layout:
        return
    variants = [('after_question', True), ('after_question', False), ('before_question', True), ('system', True)]
    results = {f'{position}-{copy}': [] for position, copy in variants}
    with (target / 'answers.jsonl').open('x', encoding='utf-8') as stream:
        positives = [p for p in probes(read(CASES)[split]) if 'versions' in p]
        for i, probe in enumerate(positives):
            offset = i % len(variants)
            for position, copy in variants[offset:] + variants[:offset]:
                settings = {**PROBE_SETTINGS, 'structural_evidence_position': position,
                            'structural_evidence_copy': copy}
                chat.free_history.clear()
                start = time.perf_counter()
                result = chat.free_answer_with_structured_memory(probe['question'], revision_lookup=True,
                                                                revision_pairs=True, **settings)
                elapsed = (time.perf_counter() - start) * 1000
                if not evaluate_read(probe, result['structural_evidence'], events):
                    raise ValueError('Incorrect source evidence')
                row = {'probe': probe, 'settings': settings, 'elapsed_ms': elapsed, 'result': result,
                       **lexical(probe, result['answer'])}
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                stream.flush()
                results[f'{position}-{copy}'].append(row)
            print(i+1, [r[-1]['ordered_once'] for r in results.values()], flush=True)
    if file_sha256(chat.structural_journal_path) != audit['journal_sha256'] or manifest['inputs'] != bindings():
        raise ValueError('Input changed during generation')
    summary = {arm: {**{k: sum(row[k] for row in rows) for k in ('both', 'ordered_once', 'extra')},
                     'p95_ms': p95([row['elapsed_ms'] for row in rows])} for arm, rows in results.items()}
    save(target / 'result.json', {'summary': summary, 'publishable': False,
         'answers_sha256': file_sha256(target / 'answers.jsonl'), 'audit_sha256': file_sha256(target / 'audit.json')})
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('split', choices=SPLITS)
    parser.add_argument('--layout', action='store_true')
    args = parser.parse_args()
    run(args.trial.resolve(), args.split, args.layout)
