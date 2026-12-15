"""Bind eight synthetic spoken corrections to SQLite effects and replay their withdrawal."""

import argparse
import json
from pathlib import Path

import torch

from scripts import audit_spora_ui_modalities as modes
from scripts import verify_spora_ui_pointer_feedback as audit


demo = audit.demo
pilot = audit.pilot
experiment = audit.experiment


def dataset():
    rows = []
    for split, names, orders in (
        ('feedback', modes.capture.NAMES, ((0, 2), (2, 0), (1, 3), (3, 1))),
        ('reworded', ('把最小的放开头', '把最大的放开头', '去掉零和负数', '去掉零和正数'),
         ((0, 2), (2, 0), (1, 3), (3, 1))),
        ('composed', ('把最小的放开头', '把最大的放开头', '去掉零和负数', '去掉零和正数'),
         ((0, 3), (3, 0), (1, 2), (2, 1))),
    ):
        for i, j in orders:
            for layout, prefix in [('row', '左右并排'), ('col', '上下排列')]:
                rows.append(dict(split=split, labels=list(pilot.SQL), layout=layout,
                                 selected=[pilot.SQL[i], pilot.SQL[j]],
                                 question=f'{prefix}两个按钮，先是{names[i]}，再是{names[j]}。'))
    if len({r['question'] for r in rows}) != len(rows):
        raise ValueError('Duplicate request')
    return rows


def collect(folder, rows, feature_digest):
    folder.mkdir(parents=True, exist_ok=False)
    effects = demo.restart()
    key = demo.Ed25519PrivateKey.generate()
    public = key.public_key()
    store = demo.open_state(folder / 'ledger.json', demo.DIGEST)
    indices = [i for i, r in enumerate(rows) if r['split'] == 'feedback']
    journal = [experiment.execute(store, key, i, rows[i], effects) for i in indices]
    stages = {}
    for name, removed in zip(audit.STAGES, [0, 1, len(indices)], strict=True):
        proofs = {i: experiment.verified(store, public, rows[i], i, journal[i]) for i in indices}
        for i in indices[:removed]:
            live, action, _, _ = proofs[i][0]
            live.withdraw(action, key)
        stages[name] = dict(active=experiment.active(proofs), head=store.state.ledger_head_hash,
                            ledger_count=store.state.ledger_event_count)
    evidence = dict(stages=stages, journal=journal, features=feature_digest,
                    public_key=public.public_bytes(demo.Encoding.Raw, demo.PublicFormat.Raw).hex())
    (folder / 'evidence.json').write_bytes(demo.canonical_payload(evidence))


def update(parent, anchors, rows, x, active):
    if len(set(active)) != len(active) or any(
            type(i) is not int or i < 0 or i >= len(rows) or rows[i]['split'] != 'feedback' for i in active):
        raise ValueError('Unexpected correction')
    params = {k: v.clone() for k, v in parent.items()}
    if active:
        new = pilot.heads.feedback_head(parent, anchors, x[active], [rows[i] for i in active])
        params['slot_w'] = new['slot_w']
    return params


def evaluate(rows, x, head):
    predictions, _ = pilot.score(rows, x, head)
    scores = {}
    for r, p in zip(rows, predictions, strict=True):
        if r['layout'] == 'text':
            continue
        count = scores.setdefault(r['split'], dict(n=0, ordered=0, unordered=0))
        count['n'] += 1
        count['ordered'] += r['selected'] == p['slots']
        count['unordered'] += set(r['selected']) == set(p['slots'])
    return scores, pilot.fingerprint(predictions)


def run(source, folder, verify):
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha

    torch.set_num_threads(1)
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Unexpected backbone')
    history, features = pilot.load(source)
    parent = pilot.train(history, features, [])
    anchors = features[[i for i, r in enumerate(history) if r['split'] == 'train']]
    rows = dataset()
    x = modes.load(folder, 'controls', rows, WEIGHT_SHA)
    output = folder / 'feedback'
    result = output / 'result.json'
    reference = json.loads(result.read_bytes()) if verify else None
    feature_digest = audit.digest(folder / 'controls.pt')
    if not verify:
        collect(output, rows, feature_digest)
    evidence = json.loads((output / 'evidence.json').read_bytes())
    if evidence['features'] != feature_digest:
        raise ValueError('Mismatched evidence features')
    audit.replay_ledger(json.loads((output / 'ledger.json').read_bytes()), evidence, rows, list(range(8)))
    results = {}
    all_rows = rows + [dict(r, split='prior_' + r['split']) for r in history]
    all_x = torch.cat((x, features))
    for name in ('initial', *audit.STAGES):
        active = [] if name == 'initial' else evidence['stages'][name]['active']
        head = update(parent, anchors, rows, x, active)
        path = output / (name + '.pt')
        if not verify:
            torch.save(head, path)
        checksum = reference['results'][name]['weights'] if verify else audit.digest(path)
        saved = audit.check_head(path, parent if not active else head, checksum)
        scores, predictions = evaluate(all_rows, all_x, saved)
        results[name] = dict(scores=scores, predictions=predictions, weights=audit.digest(path))
        print(name, scores)
    if results['withdrawn']['predictions'] != results['initial']['predictions']:
        raise ValueError('Failed rollback')
    paths = [Path(p) for p in (__file__, audit.__file__, pilot.__file__, pilot.heads.__file__,
                               experiment.__file__, demo.__file__, modes.__file__)]
    paths.extend([source / 'capture.pt', folder / 'controls.pt', output / 'evidence.json', output / 'ledger.json'])
    report = dict(synthetic=True, format='spora-ui-spoken-feedback-v1', results=results,
                  inputs={p.name: audit.digest(p) for p in paths})
    if verify:
        if reference != report:
            raise ValueError('Spoken feedback replay mismatch')
    else:
        result.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('folder', type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--capture', action='store_true')
    action.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.capture:
        args.folder.mkdir(parents=True, exist_ok=False)
        rows = dataset()
        x, base = pilot.capture(rows)
        torch.save(dict(features=x, **modes.pooling.capture.metadata(rows, base)), args.folder / 'controls.pt')
    else:
        run(args.source, args.folder, args.verify)
