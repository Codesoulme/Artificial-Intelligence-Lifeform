"""Two restarts after simulated corrections, with separate retained histories and pending receipts."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_feedback_learning as learning
from scripts import audit_spora_coordinates as parent
from scripts.run_spora_revision_pairs import file_sha256, read, save
from spora.research_relation_admission import AdmissionTrace
from spora.research_revision_ledger import verify_ledger_segments, write_ledger_segment


SOURCE = ROOT / 'runs/research/spora-feedback-learning-v1-20261214'
PIN = 'ebc99f834d2d9b1ff5e12ce12f563a7e48f33355c23cb201d1455151fe5abf41'
NAME = parent.replay.NAME


def cases():
    report = read(SOURCE / 'result.json')
    if (file_sha256(SOURCE / 'result.json') != PIN or file_sha256(SOURCE / 'predictions.json') != report['predictions']
            or file_sha256(SOURCE / 'manifest.json') != report['manifest']
            or read(SOURCE / 'manifest.json')['inputs'] != learning.bind()):
        raise ValueError('Unbound predictions')
    predictions = read(SOURCE / 'predictions.json')
    groups = learning.source.partitions()
    for split, arm in [('regression', 'parent'), ('transfer', 'feedback2-protected')]:
        for i, ((field, a, b, _), out) in enumerate(zip(groups[split], predictions[arm][split], strict=True)):
            yield f'{split}/{i}', field, a, b, out['decision']


def append(root, events):
    first = events[0]
    return write_ledger_segment(root, events, start_version=first['state_version'],
        initial_parent_event_id=first['parent_event_id'], initial_parent_hash=first['parent_hash'])


def open_trace(root, manifests):
    verified = verify_ledger_segments(manifests, root)
    return AdmissionTrace.replay(verified['events'])


def prepare(root):
    root.mkdir(exist_ok=False)
    segments = {}
    for key, field, before, after, decision in cases():
        if key.startswith('regression/'):
            original = learning.source.PREVIOUS
            index = key.split('/')[1]
            manifest = read(original / 'result.json')['segments'][int(index)]
            relative = manifest['path']
            if not (original / index / relative).resolve().is_relative_to((original / index).resolve()):
                raise ValueError('Invalid segment path')
            (root / key / relative).parent.mkdir(parents=True, exist_ok=False)
            shutil.copyfile(original / index / relative, root / key / relative)
        else:
            observation = parent.observe(field, before, after, decision)
            manifest = append(root / key, observation.ledger.ledger_events)
        segments[key] = [manifest]
    save(root / 'initial.json', {'segments': segments, 'source': PIN, 'script': file_sha256(__file__)})
    print(len(segments), 'initial episodes')


def revert(trace, field, decision):
    if decision == 'change':
        status = trace.submit('undo', NAME, field, source='user_undo', action='undo', reference='proposal')
        if status != 'restored':
            raise ValueError('Undo failed')
    else:
        status = trace.submit('cancel', NAME, field, source='user_undo', action='withdraw', reference='proposal')
        if status != 'withdrawn':
            raise ValueError('Withdrawal failed')
    return status


def resume(root, *, final):
    start = read(root / 'initial.json')
    if start['script'] != file_sha256(__file__) or start['source'] != PIN:
        raise ValueError('Restart inputs changed')
    continuation = {}
    if final:
        prior = read(root / 'reverted.json')
        if prior['initial'] != file_sha256(root / 'initial.json'):
            raise ValueError('Different initial state')
        continuation = prior['segments']
    counts = Counter()
    for key, field, before, after, decision in cases():
        first = start['segments'][key]
        address = NAME, field
        reference = parent.observe(field, before, after, decision)
        if final:
            revert(reference, field, decision)
        trace = open_trace(root / key, first + ([continuation[key]] if final else []))
        if (trace.receipts != reference.receipts or trace.pending != reference.pending
                or trace.history != reference.history or list(trace.receipts) != list(reference.receipts)):
            raise ValueError('Receipt or history diverged')
        if not final:
            offset = trace.ledger.ledger_event_count
            counts[revert(trace, field, decision)] += 1
            continuation[key] = append(root / key, trace.ledger.ledger_events[offset:])
            continue
        if trace.current(*address).value != before or 'proposal' in trace.pending:
            raise ValueError('Revoked value became current')
        target, expected = ('report', 'expired') if decision == 'change' else ('proposal', 'unmatched')
        status = trace.submit('late', *address, source='user_confirmation', action='confirm', reference=target)
        if status != expected or trace.current(*address).value != before:
            raise ValueError('Late confirmation changed the active value')
        counts[status] += 1
        if [v.value for v in trace.history[address]] != ([before, after, before] if decision == 'change' else [before]):
            raise ValueError('Historical projection changed')
        trace.ledger.verify_event_ledger()
    if sum(counts.values()) != 112:
        raise ValueError('Missing episode')
    if final:
        save(root / 'verified.json', {'reverted': file_sha256(root / 'reverted.json'), 'checks': counts,
                                      'synthetic': True, 'publishable': False})
    else:
        save(root / 'reverted.json', {'initial': file_sha256(root / 'initial.json'), 'checks': counts,
                                      'segments': continuation})
    print(counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('stage', choices=('prepare', 'revert', 'verify'))
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.output.resolve())
    else:
        resume(args.output.resolve(), final=args.stage == 'verify')
