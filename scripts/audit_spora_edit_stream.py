"""Check live local updates against refitting every prefix of the frozen simulated history."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import audit_spora_edit_transfer as transfer
from scripts.run_spora_revision_pairs import file_sha256, read, save
from spora import research_edit_stream as stream
import torch


def run(root):
    audit = transfer.audit
    if file_sha256(root / 'manifest.json') != transfer.PIN:
        raise ValueError('Different frozen projection')
    manifest = read(root / 'manifest.json')
    inputs, old, _, heads, _, _ = audit.sources()
    if inputs != manifest['inputs'] or file_sha256(root / 'local.pt') != manifest['artifacts']['local.pt']:
        raise ValueError('Source mismatch')
    first, second, third = [read(audit.PREVIOUS / name) for name in ('initial.json', 'recalled.json', 'verified.json')]
    log = audit.scope.verify_ledger_segments(first['segments'] + [second['segment'], third['post_checks']], audit.PREVIOUS)
    if log['head_hash'] != inputs['ledger']:
        raise ValueError('Wrong history')
    observations = {}
    for group in audit.learn.ROUNDS:
        for i, (row, feature) in enumerate(zip(old[group], audit.learn.tensor(group, old[group]), strict=True)):
            observations[f'{group}:{i}:review'] = (*row[:3], feature)
    state = stream.EditStream(heads)
    sample = next(iter(observations.values()))
    changes = []
    unchanged = 0
    stale = 0
    for i, event in enumerate(log['events'], 1):
        trace = audit.scope.ScopedAliasTrace.replay(log['events'][:i])
        try:
            state.read(trace, *sample)
        except ValueError as error:
            if 'Stale evidence' not in str(error):
                raise
            stale += 1
        else:
            raise ValueError('Stale read accepted')
        previous = state.packet
        dirty = state.refresh(trace, observations)
        for key in previous.keys() - dirty:
            if previous[key] is not state.packet[key]:
                raise ValueError('Unexpected reallocation')
            unchanged += 1
        available = {k: v for k, v in observations.items() if k in trace.receipts}
        pairs = audit.edits.reviewed_pairs(trace, available)
        expected = audit.edits.fit_local(heads, pairs)
        audit.check_packet(state.packet, expected)
        if state.read(trace, *sample) != audit.edits.local_read(expected, heads, *sample):
            raise ValueError('Unexpected read after refresh')
        if dirty:
            changes.append(dict(version=i, event=event['event_id'], groups=len(expected),
                                reviews=len(pairs), updated=sorted(dirty)))
    audit.check_packet(state.packet, audit.load(root / 'local.pt')['packet'])
    result = dict(parent=transfer.PIN, module=file_sha256(stream.__file__), script=file_sha256(__file__),
                  verified_prefixes=len(log['events']), rejected_stale=stale, unchanged_reused=unchanged,
                  changes=changes, final_exact=True, synthetic=True, publishable=False)
    save(root / 'stream.json', result)
    print('Verified', stale, 'prefixes;', len(changes), 'updates;', unchanged, 'retained groups;',
          'peak groups', max(r['groups'] for r in changes), 'final', len(state.packet))


if __name__ == '__main__':
    torch.set_num_threads(2)
    run(Path(sys.argv[1]).resolve())
