"""Freeze interleaved synthetic relation histories and compare one vs two revision reads."""

import argparse
from copy import copy
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.prepare_spora_growth_blind import anonymize, write_review
from scripts.run_spora_revision_dev import FROZEN, PARENT_PROFILE, PARENT_JOURNAL, SELECTOR, SOURCE, verify
from scripts.run_spora_growth_structural_case_suite import PROBE_SETTINGS, file_sha256, journal_path, p95, replay_checks
from spora.research_structured_revision import revision_evidence
from spora.structural_journal import load_journal


CASES = ROOT / 'data/spora-revision-pair-v1.json'
CASE_SHA = 'fca779738e12fd0dfe452b3231c7ee9389a0f5e464a8b1f2f06da0465206ec2b'
SPLITS = ('development', 'heldout')
ARMS = ('single', 'pair')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)


def bindings():
    verify()
    if file_sha256(CASES) != CASE_SHA:
        raise ValueError('Changed pair matrix')
    paths = (CASES, Path(__file__), ROOT / 'scripts/deepseek_spora_runtime_chat.py',
             ROOT / 'spora/structural_journal.py', ROOT / 'spora/structured_text_memory.py',
             ROOT / 'spora/research_structured_revision.py', ROOT / 'spora/research_version_timeline.py',
             ROOT / 'spora/revision_routing.py', ROOT / 'spora/structured_recall.py')
    return {str(p): file_sha256(p) for p in (*paths, *FROZEN)}


def exposures(data):
    for version in range(3):
        for key, name, homes, jobs in data['people']:
            yield key, 'residence', name, '住在' + homes[version], version > 0
            yield key, 'occupation', name, '职业是' + jobs[version], version > 0


def load_chat(path):
    import torch
    from scripts.deepseek_spora_runtime_chat import load_structural_free_chat, attach_structural_selector

    torch.set_num_threads(2)
    chat = load_structural_free_chat(checkpoint=path, journal=True, chunked_relations=True)
    attach_structural_selector(chat, SELECTOR, gain=16.0)
    chat._frozen_structured_codec = chat._structured_codec()
    return chat


def ingest_explicit_change(chat, key, relation, name, fact, replace):
    """Only the frozen, explicitly superseding synthetic stream has this authority."""
    if replace:
        prior = chat.read_structured_relation(key, relation)
        if not prior or prior['identity_text'] != name or prior['fact_text'].strip() == fact.strip():
            raise ValueError('Expected a changed value for the same existing subject')
    result = chat.observe_structured_relation(key, relation, name, fact, replace_existing=replace,
                                             retain_previous=replace, minimum_write_strength=0.20, fact_novelty=True)
    if result['action'] != 'structured_text_written':
        raise ValueError(f'Write failed: {result}')
    return result


def prepare(output, inputs):
    data = read(CASES)
    output.mkdir(exist_ok=False)
    shutil.copyfile(CASES, output / 'cases.json')
    parent_path = output / 'parent.pt'
    shutil.copyfile(PARENT_PROFILE, parent_path)
    shutil.copyfile(PARENT_JOURNAL, journal_path(parent_path))
    parent = load_chat(parent_path)
    journals = {}
    for split in SPLITS:
        chat = copy(parent)
        profile = output / f'{split}.pt'
        shutil.copyfile(parent_path, profile)
        shutil.copyfile(journal_path(parent_path), journal_path(profile))
        chat.profile_pointer_path = chat.working_checkpoint_path = profile
        chat.structural_journal_path = journal_path(profile)
        writes = [ingest_explicit_change(chat, *event) for event in exposures(data[split])]
        save(output / f'{split}-writes.json', writes)
        journals[split] = file_sha256(journal_path(profile))
        if parent.state.structured_text.revision != 3 or chat.state.structured_text.revision != 15:
            raise ValueError('State leakage or missing write')
        print(split, '12 interleaved writes', flush=True)
    if inputs != bindings():
        raise ValueError('Inputs changed while writing')
    save(output / 'manifest.json', {'inputs': inputs, 'journals': journals, 'synthetic': True})


def probes(data):
    for key, name, homes, jobs in data['people']:
        for field, prompt, versions in data['pairs']:
            values = homes if field == 'residence' else jobs
            yield {'key': key, 'name': name, 'question': prompt.format(name=name), 'field': field,
                   'versions': versions, 'values': [values[v - 1] for v in versions],
                   'other': [v for v in homes + jobs if v not in [values[n - 1] for n in versions]]}
        for reason, prompt in data['controls']:
            yield {'key': key, 'name': name, 'question': prompt.format(name=name), 'reason': reason}


def evaluate_read(probe, evidence, events):
    if 'reason' in probe:
        if evidence is None:
            return probe['reason'] == 'outside_scope'
        return (evidence.get('kind') == 'structured_memory_miss' and evidence['reason'] == probe['reason']
                and not any(k in evidence for k in ('records', 'answer', 'fact_text')))
    records = (evidence or {}).get('records', [])
    timeline = [e for e in events if e['entity'] == probe['key'] and e['relation'] == probe['field']]
    return len(records) == 2 and all(
        r['key'] == probe['key'] and r['identity_text'] == probe['name'] and r['relation_label'] == probe['field']
        and r['local_version'] == v and r['revision'] == timeline[v-1]['revision_after']
        and r['fact_text'] == timeline[v-1]['fact_text']
        and r['relation_temporal'] == ('current' if v == len(timeline) else 'past')
        for r, v in zip(records, probe['versions'], strict=True))


def lexical(probe, answer):
    first, second = probe['values']
    extra = any(v in answer for v in probe['other'])
    both = first in answer and second in answer
    ordered = both and answer.index(first) < answer.index(second)
    return {'both': both, 'extra': extra, 'ordered_once': ordered and not extra
            and answer.count(first) == answer.count(second) == 1}


def regressions(chat, data):
    checks = []
    for _, name, _, _ in data['people']:
        for category, pattern, version in read(SOURCE)['probes']:
            if category == 'conflict':
                continue  # Multi-version reads now have their own positive cases.
            question = pattern.format(name=name)
            old = revision_evidence(chat, question)
            new = revision_evidence(chat, question, allow_pair=True)
            checks.append({'question': question, 'unchanged': old == new})
    for question, key, fact in read(SOURCE)['legacy_controls']:
        result = revision_evidence(chat, question, allow_pair=True)
        checks.append({'question': question, 'unchanged': (result or {}).get('key') == key
                       and (result or {}).get('fact_text') == fact})
    return checks


def evaluate(output, split, inputs):
    import torch

    manifest = read(output / 'manifest.json')
    data = read(CASES)[split]
    profile = output / f'{split}.pt'
    if (manifest['inputs'] != inputs or file_sha256(output / 'cases.json') != CASE_SHA
            or file_sha256(profile) != FROZEN[PARENT_PROFILE]):
        raise ValueError('Frozen inputs changed')
    history = load_journal(journal_path(profile), file_sha256(profile))
    events = [r['event'] for r in history['events']]
    actual = [(e['entity'], e['relation'], e['identity_text'], e['fact_text'], e['replace_existing']) for e in events[3:]]
    if (history['digest'] != manifest['journals'][split] or actual != list(exposures(data))
            or any(e['minimum_write_strength'] != 0.20 or e.get('novelty_basis') != 'fact_content_v1'
                   for e in events[3:])
            or history['events'][:3] != load_journal(PARENT_JOURNAL, FROZEN[PARENT_PROFILE])['events']):
        raise ValueError('Unexpected timeline')
    destination = output / split
    destination.mkdir(exist_ok=False)
    chat = load_chat(profile)
    checks = replay_checks(chat, profile)
    if len(checks) != 15 or not all(r['passed'] for r in checks):
        raise ValueError('Revision replay failed')
    regression = regressions(chat, data)
    rows = []
    for probe in probes(data):
        evidence = revision_evidence(chat, probe['question'], allow_pair=True, include_miss=True)
        rows.append({'probe': probe, 'evidence': evidence, 'selection_ok': evaluate_read(probe, evidence, events)})
    save(destination / 'selection.json', {'rows': rows, 'regressions': regression, 'replay': checks})
    positive = [r for r in rows if 'values' in r['probe']]
    controls = [r for r in rows if 'reason' in r['probe']]
    if (len(positive), len(controls), len(regression)) != (8, 12, 28):
        raise ValueError('Unexpected matrix size')
    summary = {'selected': sum(r['selection_ok'] for r in positive), 'controls': sum(r['selection_ok'] for r in controls),
               'legacy_loss': sum(not r['unchanged'] for r in regression)}
    print(split, summary, flush=True)
    gates = read(CASES)['gates']
    selection_pass = (summary['selected'] / len(positive) >= gates['selection']
                      and len(controls) - summary['controls'] <= gates['false_reads']
                      and summary['legacy_loss'] <= gates['legacy_loss'])
    torch.cuda.reset_peak_memory_stats()
    review, answers = {}, {arm: {} for arm in ARMS}
    with (destination / 'answers.jsonl').open('x', encoding='utf-8') as stream:
        for i, row in enumerate(rows):
            probe = row['probe']
            key = (split, i)
            review[key] = ({'entity_key': probe['key']}, probe)
            for arm in (ARMS if i % 2 == 0 else ARMS[::-1]):
                chat.free_history.clear()
                start = time.perf_counter()
                result = chat.free_answer_with_structured_memory(probe['question'], revision_lookup=True,
                                                                revision_pairs=arm == 'pair', **PROBE_SETTINGS)
                elapsed = 1000 * (time.perf_counter() - start)
                if arm == 'pair' and (result['structural_evidence'] or result['structural_miss']) != row['evidence']:
                    raise ValueError('Reader and selection disagree')
                stats = lexical(probe, result['answer']) if 'values' in probe else {}
                answers[arm][key] = row[arm] = {'result': result, 'ms': elapsed, **stats}
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            stream.flush()
            print(split, i+1, row['pair'].get('ordered_once'), flush=True)
    for arm in ARMS:
        summary[arm] = {k: sum(r[arm][k] for r in positive) for k in ('both', 'extra', 'ordered_once')}
        summary[arm]['p95_ms'] = p95([r[arm]['ms'] for r in rows])
    pair = summary['pair']
    if (bindings() != inputs or file_sha256(profile) != FROZEN[PARENT_PROFILE]
            or file_sha256(journal_path(profile)) != history['digest']):
        raise ValueError('Inputs changed during evaluation')
    summary['screen_pass'] = (selection_pass and pair['ordered_once'] / len(positive) >= gates['ordered_generation']
                              and pair['extra'] <= gates['contamination'] and pair['p95_ms'] <= gates['p95_ms'])
    digests = {name: file_sha256(destination / name) for name in ('selection.json', 'answers.jsonl')}
    pairs, mapping = anonymize(review, answers, events)
    write_review(destination / 'review', digests, pairs, mapping)
    save(destination / 'result.json', {'summary': summary, 'settings': PROBE_SETTINGS, 'inputs': inputs,
         'artifacts': digests, 'journal_sha256': history['digest'], 'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
         'split': split, 'synthetic': True, 'reviewed': False, 'publishable': False})
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('stage', choices=('prepare', *SPLITS))
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.output.resolve(), bindings())
    else:
        evaluate(args.output.resolve(), args.stage, bindings())
