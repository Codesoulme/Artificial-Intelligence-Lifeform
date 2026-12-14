"""Paired selection on independent synthetic development rotations, never a release gate."""

import argparse
from copy import copy
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_spora_growth_structural_case_suite import (
    PARENT_PROFILE, PARENT_JOURNAL, SELECTOR, file_sha256, journal_path, p95,
)
from spora.research_structured_revision import revision_evidence


SOURCE = ROOT / 'data/spora-growth-revision-dev-v1.json'
FROZEN = {
    SOURCE: 'abc86579f5cccb2cdcf16918900daf4d26e731c56b3b8431609c14ad2bbfe8c4',
    PARENT_PROFILE: '0efc4a94d9aebf198fcb0098c7b9bbaca2f968feab452d1b75f4133303487d83',
    PARENT_JOURNAL: 'fd736e4c77e22cce2d1069ed41f250753b75e75899ed93fa8eb1485faefb9f37',
    SELECTOR: '95cd5c1ead6c9ea966adf255c59bd7e432984de6c05e646967b650bd37ba15da',
}


def verify():
    for path, digest in FROZEN.items():
        if file_sha256(path) != digest:
            raise ValueError(f'Changed input: {path}')


def paired_read(chat, question, category, target=None):
    row = {'category': category, 'question': question, 'expected': target}
    for arm, lookup in [('baseline', chat.structured_memory_answer),
                        ('candidate', lambda q: revision_evidence(chat, q))]:
        start = time.perf_counter()
        evidence = lookup(question)
        elapsed = 1000 * (time.perf_counter() - start)
        if target is None:
            passed = evidence is None
        else:
            passed = bool(evidence and all(evidence.get(k) == v for k, v in target.items()))
        row[arm] = {'passed': passed, 'evidence': evidence, 'ms': elapsed}
    return row


def summarize(rows, gates):
    summary = {}
    positives = [r for r in rows if r['expected'] is not None and r['category'] != 'legacy']
    negatives = [r for r in rows if r['expected'] is None and r['category'] != 'legacy']
    legacy = [r for r in rows if r['category'] == 'legacy']
    if (len(positives), len(negatives), len(legacy)) != (128, 96, 16):
        raise ValueError('Incomplete development matrix')
    for arm in ('baseline', 'candidate'):
        summary[arm] = {
            'correct_positive': sum(r[arm]['passed'] for r in positives),
            'false_reads': sum(not r[arm]['passed'] for r in negatives),
            'legacy_correct': sum(r[arm]['passed'] for r in legacy),
            'lookup_p95_ms': p95([r[arm]['ms'] for r in rows]),
        }
    lost = sum(r['baseline']['passed'] and not r['candidate']['passed'] for r in legacy)
    candidate = summary['candidate']
    summary['legacy_regressions'] = lost
    summary['selection_gate'] = (candidate['correct_positive'] >= len(positives) * gates['positive_min']
                                 and candidate['false_reads'] <= gates['negative_false_reads_max']
                                 and lost <= gates['legacy_regressions_max'])
    return summary


def rotation(parent, output, data, offset):
    # Writes replace the immutable state on this instance. Only the frozen backbone is shared.
    chat = copy(parent)
    chat.free_history = []
    path = output / f'rotation-{offset}.pt'
    shutil.copyfile(PARENT_PROFILE, path)
    shutil.copyfile(PARENT_JOURNAL, journal_path(path))
    chat.profile_pointer_path = chat.working_checkpoint_path = path
    chat.structural_journal_path = journal_path(path)
    rows, writes = [], []
    people = data['people']
    histories = data['histories']
    for index, (entity, name) in enumerate(people):
        history = histories[(index + offset) % len(histories)]
        for number, fact in enumerate(history, 1):
            write = chat.observe_structured_relation(entity, data['relation'], name, fact,
                    replace_existing=number > 1, retain_previous=number > 1)
            if write['action'] != 'structured_text_written':
                raise ValueError(f'Write failed: {write}')
            writes.append({'entity': entity, 'fact': fact, 'revision': write['revision']})
            if number == 1:
                rows.append(paired_read(chat, data['single_record_probe'].format(name=name), 'no_history'))
    for index, (entity, name) in enumerate(people):
        history = histories[(index + offset) % len(histories)]
        revisions = [w['revision'] for w in writes if w['entity'] == entity]
        for category, pattern, version in data['probes']:
            target = None if version is None else {
                'key': entity, 'identity_text': name, 'relation_label': data['relation'],
                'revision': revisions[version - 1], 'fact_text': history[version - 1],
                'relation_temporal': 'current' if version == len(history) else 'past',
            }
            rows.append(paired_read(chat, pattern.format(name=name), category, target))
    for question, entity, fact in data['legacy_controls']:
        target = None if fact is None else {'key': entity, 'fact_text': fact, 'relation_label': 'drink_preference'}
        rows.append(paired_read(chat, question, 'legacy', target))
    if parent.state.structured_text.revision != 3 or chat.state.structured_text.revision != 15:
        raise ValueError('Rotation leaked state')
    if file_sha256(path) != FROZEN[PARENT_PROFILE] or file_sha256(journal_path(path)) != chat._working_sha256:
        raise ValueError('Rotation input changed')
    return {'offset': offset, 'rows': rows, 'writes': writes, 'journal_sha256': file_sha256(journal_path(path))}


def run(output):
    import torch
    from scripts.deepseek_spora_runtime_chat import load_structural_free_chat, attach_structural_selector

    verify()
    data = json.loads(SOURCE.read_text(encoding='utf-8'))
    output.mkdir(exist_ok=False)
    shutil.copyfile(SOURCE, output / 'frozen.json')
    path = output / 'parent.pt'
    shutil.copyfile(PARENT_PROFILE, path)
    shutil.copyfile(PARENT_JOURNAL, journal_path(path))
    torch.set_num_threads(2)
    parent = load_structural_free_chat(checkpoint=path, journal=True, chunked_relations=True)
    attach_structural_selector(parent, SELECTOR, gain=16.0)
    parent._frozen_structured_codec = parent._structured_codec()
    rows = []
    for offset in range(len(data['people'])):
        result = rotation(parent, output, data, offset)
        rows.extend(result['rows'])
        (output / f'rotation-{offset}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        print('rotation', offset, len(rows), flush=True)
    verify()
    summary = summarize(rows, data['gates'])
    report = {'scope': data['scope'], 'publishable': False, 'summary': summary,
              'inputs': {str(k): v for k, v in FROZEN.items()},
              'scripts': {str(p): file_sha256(p) for p in (Path(__file__),
                  ROOT / 'spora/research_structured_revision.py', ROOT / 'scripts/deepseek_spora_runtime_chat.py')},
              'rotations': [file_sha256(output / f'rotation-{i}.json') for i in range(4)]}
    (output / 'result.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    run(parser.parse_args().output.resolve())
