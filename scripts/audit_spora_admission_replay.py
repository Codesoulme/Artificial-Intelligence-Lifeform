"""Replay isolated synthetic receipts into full DeepSeek SPORA relation packets."""

import argparse
from copy import copy
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_admission_probe as probe
from scripts import run_spora_revision_pairs as suite
from scripts.run_spora_revision_pairs import file_sha256, journal_path, read, save
from spora.research_relation_admission import AdmissionTrace
from spora.research_revision_ledger import read_ledger_segment, write_ledger_segment


SOURCE = ROOT / 'runs/research/spora-admission-probe-v1-20261214'
DIGEST = '52775b8286b61672fafed53581b16eecaee4f82b85276dcb89b2ca6d28e3f5cf'
NAME = '季晴'
ENTITY = 49


def signals():
    info = read(SOURCE / 'result.json')
    if (file_sha256(SOURCE / 'result.json') != DIGEST or info['inputs'] != probe.inputs()
            or info['head'] != file_sha256(SOURCE / 'prototype.pt')
            or info['results'] != file_sha256(SOURCE / 'results.jsonl')):
        raise ValueError('Unexpected prototype source')
    rows = [json.loads(r) for r in (SOURCE / 'results.jsonl').read_text('utf-8').splitlines()]
    if [[r[k] for k in ('field', 'before', 'after', 'label')] for r in rows] != probe.partitions()[1]:
        raise ValueError('Signals do not match transfer set')
    return rows


def bindings():
    paths = [Path(__file__), *(ROOT / 'spora' / f'research_revision_{n}.py' for n in ('ledger', 'state')),
             ROOT / 'spora/research_relation_admission.py', SOURCE / 'result.json']
    return {str(p): file_sha256(p) for p in paths}


def episode(field, before, after, prediction):
    trace = AdmissionTrace()
    key = NAME, field
    def send(event, source, action, expected, value=None, reference=None, signal=None, *, address=key):
        status = trace.submit(event, *address, source=source, action=action, value=value,
                              reference=reference, signal=signal)
        if status != expected:
            raise ValueError(f'Unexpected decision for {event}: {status}')

    send('base', 'user_statement', 'observe', 'initial', before)
    send('repeat', 'user_statement', 'correct', 'repeat', before, 'base', 'change')
    for src in ('unknown', 'document', 'model_inference'):
        send(src, src, 'correct', 'pending', after, 'base', 'change')
    send('mention', 'user_statement', 'observe', 'pending', after, 'base', 'change')
    send('withdraw', 'user_undo', 'withdraw', 'withdrawn', reference='mention')
    send('revoked', 'user_confirmation', 'confirm', 'unmatched', reference='mention')
    send('other', 'user_confirmation', 'confirm', 'unmatched', reference='document', address=('陆遥', field))
    send('unauthorized', 'web', 'confirm', 'unmatched', reference='document')
    send('proposal', 'user_statement', 'correct', 'corrected' if prediction == 'change' else 'pending',
         after, 'base', prediction)
    # Separate, counterfactual review exercise. Never credit a confirmation to the predictor.
    if prediction != 'change':
        send('review', 'user_confirmation', 'confirm', 'confirmed', reference='proposal')
    active = trace.current(*key).event
    send('outdated', 'user_statement', 'correct', 'stale', before, 'base', 'change')
    send('restore', 'user_undo', 'undo', 'restored', reference=active)
    send('aba', 'user_confirmation', 'confirm', 'expired', reference='document')
    if [b.value for b in trace.history[key]] != [before, after, before]:
        raise ValueError('Unexpected history after undo')
    trace.ledger.verify_event_ledger()
    return trace


def prepare(root):
    rows = signals()
    root.mkdir(exist_ok=False)
    segments = []
    for i, row in enumerate(rows):
        trace = episode(row['field'], row['before'], row['after'], row['prediction'])
        segments.append(write_ledger_segment(root / str(i), trace.ledger.ledger_events))
    save(root / 'manifest.json', {'inputs': bindings(), 'segments': segments, 'synthetic': True})
    print(len(segments), 'isolated ledger segments')


def project(parent, field, history):
    # Materialize reviewed events in a transient state. Do not write into the runtime journal.
    chat = copy(parent)
    if chat.read_structured_relation(ENTITY, field) is not None:
        raise ValueError('Expected unused synthetic address')
    tok, codec = chat.tokenizer, chat._structured_codec()
    identity = tok.encode(NAME, add_special_tokens=False)
    config = chat.organism.config
    observations = []
    for binding in history:
        ids = tok.encode(binding.value, add_special_tokens=False)
        if set(identity + ids).intersection(tok.all_special_ids):
            raise ValueError('Special tokens cannot be projected')
        packet, bounds = codec.encode_record(identity, ids)
        updated = chat.state.structured_text.put_relation(ENTITY, field, packet.cpu(), bounds,
            config.memory_width, config.key_count, replace_existing=bool(observations), retain_previous=True)
        chat.state = replace(chat.state, structured_text=updated)
        observations.append({'event': binding.event, 'value': binding.value, 'revision': updated.revision})
    for item in observations:
        decoded = chat.read_structured_relation(ENTITY, field, as_of_revision=item['revision'])
        if (not decoded or decoded['revision'] != item['revision'] or decoded['identity_text'] != NAME
                or decoded['fact_text'] != item['value']):
            raise ValueError('Historical packet mismatch')
    if chat.read_structured_relation(ENTITY, field)['fact_text'] != history[-1].value:
        raise ValueError('Current value mismatch')
    return observations


def verify(root):
    rows, manifest = signals(), read(root / 'manifest.json')
    if manifest['inputs'] != bindings():
        raise ValueError('Changed replay implementation')
    target = root / 'replay'
    target.mkdir(exist_ok=False)
    profile = target / 'isolated.pt'
    shutil.copyfile(suite.PARENT_PROFILE, profile)
    shutil.copyfile(suite.PARENT_JOURNAL, journal_path(profile))
    parent = suite.load_chat(profile)
    results = []
    for i, (row, segment) in enumerate(zip(rows, manifest['segments'], strict=True)):
        events = read_ledger_segment(root / str(i), segment)
        trace = AdmissionTrace.replay(events)
        reference = episode(row['field'], row['before'], row['after'], row['prediction'])
        if (reference.receipts != trace.receipts or reference.history != trace.history or reference.pending != trace.pending
                or list(reference.receipts) != list(trace.receipts)):
            raise ValueError('Receipt drift')
        versions = trace.history[NAME, row['field']]
        packets = project(parent, row['field'], versions)
        auto = versions[1].event == 'proposal'
        results.append({'case': i, 'packets': packets, 'auto': auto, 'label': row['label'],
                        'controls': len(events) - 3 - (not auto), 'receipts': len(events)})
        if (i + 1) % 8 == 0:
            print('Verified', i + 1, flush=True)
    legacy = suite.replay_checks(parent, profile)
    if (not all(c['passed'] for c in legacy) or len(legacy) != 3 or parent.state.structured_text.revision != 3
            or file_sha256(profile) != suite.FROZEN[suite.PARENT_PROFILE]
            or file_sha256(journal_path(profile)) != suite.FROZEN[suite.PARENT_JOURNAL]
            or signals() != rows or read(root / 'manifest.json') != manifest or bindings() != manifest['inputs']):
        raise ValueError('Parent or source drift')
    summary = {'episodes': len(results), 'receipts': sum(r['receipts'] for r in results),
               'packets': sum(len(r['packets']) for r in results), 'controls': sum(r['controls'] for r in results),
               'auto_changes': sum(r['auto'] and r['label'] == 'change' for r in results),
               'auto_alias_writes': sum(r['auto'] and r['label'] == 'alias' for r in results)}
    save(target / 'result.json', {'summary': summary, 'episodes': results, 'legacy': legacy, 'synthetic': True,
        'manifest_sha256': file_sha256(root / 'manifest.json'), 'publishable': False})
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('stage', choices=('prepare', 'verify'))
    args = parser.parse_args()
    (prepare if args.stage == 'prepare' else verify)(args.output.resolve())
