"""Contrast full facts with field values under the unmodified SPORA journal and gate."""

import argparse
from copy import copy
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_pointer_transfer as transfer
from scripts import run_spora_revision_pairs as suite
from scripts.run_spora_revision_pairs import file_sha256, journal_path, read, save


DATA = ROOT / 'data/spora-revision-atomic-write-v1.json'
PINS = {DATA: '1f3f4c88b610fca16b958cc8f520b9e86fe51e5cc1de5c7f9fa344601d8718a9',
        Path(transfer.__file__): 'd0b1d1ba46e9879df3834b806366fb6f7bca9dff3cee2844a812c1d8bfbde2bd'}
PREFIX = {'occupation': '职业是', 'residence': '住在'}


def inputs():
    if any(file_sha256(p) != h for p, h in PINS.items()):
        raise ValueError('Changed diagnostic source')
    return transfer.bindings() | {str(DATA): PINS[DATA], str(Path(__file__)): file_sha256(__file__)}


def stream(data):
    for i in range(3):
        for key, name, homes, jobs in data['people']:
            yield key, 'residence', name, homes[i], i > 0
            yield key, 'occupation', name, jobs[i], i > 0


def cases():
    data = read(DATA)
    for _, _, homes, jobs in read(transfer.DATA)['people']:
        for field, values in [('residence', homes), ('occupation', jobs)]:
            for a, b in zip(values, values[1:]):
                yield 'diagnostic', field, a, b
    for split in ('heldout', 'aliases'):
        for field, a, b in data[split]:
            yield split, field, a, b


def probe(parent, field, a, b, *, controls):
    # Use transient candidate states. A blocked update cannot affect the next comparison.
    chat = copy(parent)
    def attempt(name, text, replace):
        return chat._candidate_structured_text(49, name, text, relation=field, replace_existing=replace,
                    retain_previous=replace, minimum_write_strength=.2, fact_novelty=True)

    chat.state, first = attempt('季晴', a, False)
    if chat.state is None:
        raise ValueError(first)
    candidate, decision = attempt('季晴', b, True)
    row = {'write': candidate is not None, 'strength': decision['gate']['write_strength']}
    if controls:
        invalid = [attempt('季晴', a, True), attempt('季晴', b, False), attempt('陆遥', b, True)]
        row['invalid_writes'] = sum(state is not None for state, _ in invalid)
        row['control_reasons'] = [d.get('reason', 'gate') for _, d in invalid]
    return row


def compare(parent):
    rows = []
    for split, field, a, b in cases():
        row = {'split': split, 'field': field, 'before': a, 'after': b}
        for arm, prefix in [('sentence', PREFIX[field]), ('atomic', '')]:
            row[arm] = probe(parent, field, prefix + a, prefix + b, controls=split == 'heldout')
        rows.append(row)
    gates = read(DATA)['gates']
    summary = {}
    for arm in ('sentence', 'atomic'):
        counts = {s: sum(r[arm]['write'] for r in rows if r['split'] == s) for s in ('diagnostic', 'heldout', 'aliases')}
        counts['invalid_writes'] = sum(r[arm].get('invalid_writes', 0) for r in rows)
        counts['screen_pass'] = (counts['heldout'] >= gates['changes'] * 16 and counts['aliases'] <= gates['alias_writes']
                                 and counts['invalid_writes'] <= gates['invalid_writes'])
        summary[arm] = counts
    if len(rows) != 40 or parent.state.structured_text.revision != 3:
        raise ValueError('Incomplete or leaking contrast')
    return {'rows': rows, 'summary': summary, 'publishable': False, 'synthetic': True}


def prepare(output):
    hashes = inputs()
    output.mkdir(exist_ok=False)
    profile = output / 'isolated.pt'
    shutil.copyfile(suite.PARENT_PROFILE, profile)
    shutil.copyfile(suite.PARENT_JOURNAL, journal_path(profile))
    chat = suite.load_chat(profile)
    contrast = compare(chat)
    save(output / 'contrast.json', contrast)
    print(contrast['summary'], flush=True)
    writes = []
    for event in stream(read(transfer.DATA)):
        try:
            writes.append(suite.ingest_explicit_change(chat, *event))
        except ValueError as error:
            save(output / 'deferred.json', {'event': event, 'reason': str(error), 'written': len(writes)})
            raise
    if inputs() != hashes or len(writes) != 24:
        raise ValueError('Incomplete or changed experiment')
    save(output / 'manifest.json', {'inputs': hashes, 'writes': writes, 'journal': file_sha256(journal_path(profile)),
                                    'contrast': file_sha256(output / 'contrast.json')})
    print('Atomic history complete', flush=True)


def reopen(output):
    manifest = read(output / 'manifest.json')
    profile = output / 'isolated.pt'
    history = suite.load_journal(journal_path(profile), suite.FROZEN[suite.PARENT_PROFILE])
    events = [r['event'] for r in history['events']]
    data = read(transfer.DATA)
    if (inputs() != manifest['inputs'] or file_sha256(profile) != suite.FROZEN[suite.PARENT_PROFILE]
            or history['digest'] != manifest['journal'] or file_sha256(output / 'contrast.json') != manifest['contrast']
            or history['events'][:3] != suite.load_journal(suite.PARENT_JOURNAL, file_sha256(profile))['events']
            or [(e['entity'], e['relation'], e['identity_text'], e['fact_text'], e['replace_existing'])
                for e in events[3:]] != list(stream(data)) or any(e['minimum_write_strength'] != .2
                or e.get('novelty_basis') != 'fact_content_v1' or e['retain_previous'] != e['replace_existing']
                for e in events[3:])):
        raise ValueError('Unexpected atomic timeline')
    chat = suite.load_chat(profile)
    checks = suite.replay_checks(chat, profile)
    regression = suite.regressions(chat, data)
    if len(checks) != 27 or not all(c['passed'] for c in checks) or len(regression) != 52:
        raise ValueError('Incomplete replay or regression')
    return chat, events, checks, regression


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    prepare(parser.parse_args().output.resolve())
