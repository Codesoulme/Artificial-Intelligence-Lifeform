"""Apply follow-ups on separate ledger branches and reopen them without repeating clicks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile

import torch

from scripts import audit_spora_ui_continuation as audit


demo = audit.demo
ui = audit.ui
host = audit.host


def recover_scores(folder, roots):
    from scripts.deepseek_local_baseline import WEIGHT_SHA, MODEL, sha

    data = json.loads((folder / 'scores.json').read_bytes())
    rows = list(audit.cases())
    texts = [p for mode in audit.MODES for r in rows
             for p in audit.prompts(r['codes'], roots[r['previous']].effect, r['question'], mode)]
    if (data['format'] != 'spora-ui-continuation-v1' or data['synthetic'] is not True
            or data['roots'] != audit.digest(folder / 'roots.json') or data['base'] != WEIGHT_SHA
            or sha(MODEL / 'model.safetensors') != WEIGHT_SHA
            or data['script'] != audit.digest(Path(audit.__file__))
            or data['scripts'] != {Path(m.__file__).name: audit.digest(Path(m.__file__)) for m in audit.SOURCES}
            or data['prompts'] != audit.channel.choice.pilot.fingerprint(texts)
            or len(data['scores']) != len(texts)):
        raise ValueError('Stale continuation inputs')
    scores = torch.tensor(data['scores'], dtype=torch.double).reshape(len(audit.MODES), len(rows), 2)
    return {mode: audit.decisions(batch, rows) for mode, batch in zip(audit.MODES, scores, strict=True)}


def expected(code):
    values = audit.NEXT
    return dict(A=sorted(values), B=sorted(values, reverse=True), C=[v for v in values if v > 0],
                D=[v for v in values if v < 0])[code]


def apply(folder, path, row, code, entry, public, effects, key):
    previous = row['previous']
    if path.exists():
        raise FileExistsError(path)
    copyfile(folder / (previous + '.json'), path)
    turn = audit.restore(path, previous, entry, public)
    spec = ui.build(code, effects)
    turn.revise(row['question'], spec, ui_instance_id='next')
    ui.render(code, spec)
    turn.session.render('terminal-markdown-v1')
    output = audit.click(turn.session, code, audit.NEXT)
    return dict(output=output, signature=demo.sign(turn.session, turn.catalog, key), digest=audit.digest(path))


def check(path, prior, row, code, saved, public):
    if saved['digest'] != audit.digest(path):
        raise ValueError('Different continuation ledger')
    store = demo.open_state(path, demo.DIGEST)
    store.state.verify_event_ledger()
    events = store.state.all_ledger_events()
    if (len(events) != 8 or events[:4] != prior.session.revision_state.state.all_ledger_events()
            or [e['kind'] for e in events[4:]] != ['ui.generated', 'ui.rendered', 'ui.action', 'ui.outcome']
            or events[4]['payload']['question_sha256'] != sha256(row['question'].encode()).hexdigest()):
        raise ValueError('Wrong continuation history')
    resumed = audit.continuation.VerifiedContinuation.restore(
        store, 'initial', saved['signature'], catalog=prior.catalog, public_key=public, signer=demo.SIGNER)
    current = resumed.session.current
    if (current.state_version != 1 or current.ui_instance_id != 'next' or current.pending_action['node_id'] != code
            or resumed.effect != ui.CATALOG[code][2] or ui.render(code, current.spec) != f'[{ui.CATALOG[code][0]}]'
            or saved['output'] != expected(code)):
        raise ValueError('Restored outcome mismatch')
    return saved['output'] == expected(row['expected'])


def execute(folder, out, rows, predictions, verify, *, source):
    roots, entries, public = audit.load_roots(folder)
    path = out / 'report.json'
    if verify:
        report = json.loads(path.read_bytes())
        authority = demo.Ed25519PublicKey.from_public_bytes(bytes.fromhex(report['public']))
    else:
        effects = demo.restart()
        key = demo.Ed25519PrivateKey.generate()
        authority = key.public_key()
        out.mkdir(parents=True, exist_ok=False)
    records, metrics = {}, {}
    for method, choices in predictions.items():
        metrics[method] = audit.summarize(rows, choices)
        for i, (row, code) in enumerate(zip(rows, choices, strict=True)):
            if code is None:
                continue
            if code not in tuple(row['codes']):
                raise ValueError('Off-catalog prediction')
            name = f'{method}-{i}'
            ledger = out / (name + '.json')
            old = row['previous']
            saved = report['records'][name] if verify else apply(
                folder, ledger, row, code, entries[old], public, effects, key)
            success = check(ledger, roots[old], row, code, saved, authority)
            if success != (code == row['expected']):
                raise ValueError('Prediction and operation disagree')
            records[name] = saved
    result = dict(format='spora-ui-continuation-replay-v1', synthetic=True, records=records, metrics=metrics,
                  source=source, roots=audit.digest(folder / 'roots.json'), verifier=audit.digest(Path(__file__)),
                  public=authority.public_bytes(demo.Encoding.Raw, demo.PublicFormat.Raw).hex())
    if verify:
        if result != report:
            raise ValueError('Different execution report')
    else:
        path.write_bytes(demo.canonical_payload(result))
    print(len(records), 'verified branches', metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    roots, _, _ = audit.load_roots(args.folder)
    execute(args.folder, args.folder / 'branches', list(audit.cases()), recover_scores(args.folder, roots),
            args.verify, source=audit.digest(args.folder / 'scores.json'))
