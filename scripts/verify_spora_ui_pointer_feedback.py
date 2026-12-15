"""Reconstruct each synthetic feedback stage in a fresh process, without writes to the run."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from scripts import audit_spora_ui_pointer_feedback as experiment


pilot = experiment.pilot
demo = experiment.demo
STAGES = ('learned', 'partial', 'withdrawn')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_head(path, expected, checksum):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != checksum:
        raise ValueError('Parameter digest mismatch')
    saved = torch.load(BytesIO(raw), map_location='cpu', weights_only=True)
    if saved.keys() != expected.keys() or any(
            saved[k].dtype != v.dtype or not torch.equal(saved[k], v) for k, v in expected.items()):
        raise ValueError('Reconstructed parameters differ')
    return saved


def replay_ledger(data, report, rows, corrections):
    events = data['state']['ledger_events']
    n = len(corrections)
    journal = report['journal']
    if (n < 2 or len(journal) != n or len(events) != 9 * n or data['revision'] != len(events)
            or data['state']['ledger_segments'] or data['state']['ledger_event_count'] != len(events)
            or data['state']['ledger_head_hash'] != events[-1]['event_hash']):
        raise ValueError('Incomplete evidence')
    public = demo.Ed25519PublicKey.from_public_bytes(bytes.fromhex(report['public_key']))
    for j, i in enumerate(corrections):
        for button in range(2):
            start = 8 * j + 4 * button
            batch = events[start:start+4]
            if ([e['kind'] for e in batch] != ['ui.generated', 'ui.rendered', 'ui.action', 'ui.outcome']
                    or any(e['payload']['ui_instance_id'] != f'feedback-{i}-{button}' for e in batch)
                    or batch[0]['payload']['question_sha256'] != sha256(rows[i]['question'].encode()).hexdigest()):
                raise ValueError('Unexpected correction history')
        event = events[8 * n + j]
        if (event['kind'] != 'ui.effect_withdrawn' or event['source'] != 'verified_tool'
                or event['payload']['target']['action'] != events[8 * j + 2]['event_id']):
            raise ValueError('Unexpected withdrawal')

    # Never use the final revocation set to reconstruct an earlier decision.
    with TemporaryDirectory() as tmp:
        for name, removed in zip(STAGES, (0, 1, n), strict=True):
            stage = report['stages'][name]
            count = 8 * n + removed
            head = events[count-1]['event_hash']
            if stage['ledger_count'] != count or stage['head'] != head:
                raise ValueError('Stage boundary mismatch')
            state = dict(data['state'], ledger_events=events[:count], ledger_event_count=count,
                         ledger_head_hash=head)
            path = Path(tmp) / (name + '.json')
            path.write_bytes(demo.canonical_payload(dict(data, state=state, revision=count)))
            store = demo.open_state(path, demo.DIGEST)
            store.state.verify_event_ledger()
            proofs = {i: experiment.verified(store, public, rows[i], i, entry)
                      for i, entry in zip(corrections, journal, strict=True)}
            accepted = experiment.active(proofs)
            if accepted != corrections[removed:] or stage['active'] != accepted:
                raise ValueError('Incorrect feedback dependencies')


def verify(folder, out):
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha

    torch.set_num_threads(1)
    report = json.loads((out / 'result.json').read_bytes())
    modules = (experiment, pilot, pilot.heads, experiment.ui, demo)
    if (report['format'] != 'spora-ui-pointer-feedback-v1' or report['synthetic'] is not True
            or set(report['stages']) != set(STAGES)
            or report['scripts'] != {Path(m.__file__).name: digest(Path(m.__file__)) for m in modules}
            or report['capture_sha256'] != digest(folder / 'capture.pt')
            or sha(MODEL / 'model.safetensors') != WEIGHT_SHA):
        raise ValueError('Input mismatch')
    rows, x = pilot.load(folder)
    parent = pilot.train(rows, x, [])
    before, baseline = pilot.score(rows, x, parent)
    if baseline != report['baseline']:
        raise ValueError('Baseline mismatch')
    corrections = [i for i, r in enumerate(rows) if r['split'] == 'feedback'
                   and not pilot.match(r, before[i])]
    replay_ledger(json.loads((out / 'ledger.json').read_bytes()), report, rows, corrections)
    anchors = x[[i for i, row in enumerate(rows) if row['split'] == 'train']]
    for name in STAGES:
        stage = report['stages'][name]
        indices = stage['active']
        expected = pilot.heads.feedback_head(parent, anchors, x[indices],
                                             [rows[i] for i in indices]) if indices else parent
        saved = check_head(out / (name + '.pt'), expected, stage['head_sha256'])
        predictions, summary = pilot.score(rows, x, saved)
        if (predictions != stage['predictions'] or summary != stage['summary']
                or (not indices and predictions != before)
                or any((p['layout'] == 'text') != (b['layout'] == 'text')
                       for p, b in zip(predictions, before, strict=True))):
            raise ValueError('Prediction mismatch')
    return dict(cases=len(rows), corrections=len(corrections), rollback=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    print(verify(args.folder, args.out))
