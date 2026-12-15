"""Replay synthetic UI corrections from signed local query outcomes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from scripts import audit_spora_ui_pointers as pilot
from spora.research_source_receipt import canonical_payload, create_ed25519_receipt, verify_receipt


ui = pilot.ui
demo = ui.demo
host = ui.host
VALUES = [12, -6, 1, 0, -5]


def page(row, effects):
    codes = ''.join(tuple(ui.CATALOG)[pilot.SQL.index(label)] for label in row['selected'])
    tree = ui.build(codes, effects).as_dict()
    tree['root']['type'] = row['layout']
    return host.parse_generative_ui(tree)


def execute(store, key, index, row, effects):
    spec = page(row, effects)
    records = []
    for n, node in enumerate(spec.root.children):
        instance = f'feedback-{index}-{n}'
        session = host.GenerativeUISession(store)
        session.begin(row['question'], spec, ui_instance_id=instance)
        host.render_terminal_ui(spec)
        session.render('terminal-markdown-v1')
        action = session.apply_action(node.id, node.actions[0].id, ui_instance_id=instance,
                                      requires_outcome=True)
        request = action['payload']['declared_payload']
        catalog = request['catalog']
        result = demo.execute(catalog, request['intent'], VALUES)
        state = demo.classify(catalog, VALUES, result)
        if (node.props['label'], catalog, state) != ui.CATALOG[node.id]:
            raise ValueError('Unexpected button outcome')
        session.record_outcome(action['event_id'], applied=True, state_code=state)
        records.append(dict(instance=instance, result=result,
                            signature=demo.sign(session, catalog, key)))
    body = dict(case=index, target=row, records=records)
    seal = create_ed25519_receipt(canonical_payload(body).decode(), source_kind='tool_receipt',
                                  private_key=key, signer_id=demo.SIGNER)
    return dict(body=body, seal=seal)


def verified(store, public, row, index, entry):
    body = entry['body']
    if (not verify_receipt(entry['seal'], canonical_payload(body).decode(), public_key=public,
                           expected_source_kind='tool_receipt', expected_signer_id=demo.SIGNER)
            or body['case'] != index or body['target'] != row or row['split'] != 'feedback'
            or len(body['records']) != 2):
        raise ValueError('Unbound correction')
    proofs = []
    for n, record in enumerate(body['records']):
        if record['instance'] != f'feedback-{index}-{n}':
            raise ValueError('Unexpected UI instance')
        session = host.GenerativeUISession.restore(store, record['instance'])
        context = session.model_context()
        children = context['spec']['root']['children']
        clicked = context['pending_action']
        request = clicked['declared_payload']
        catalog = request['catalog']
        label, expected_catalog, goal = ui.CATALOG[clicked['node_id']]
        if (clicked['node_id'] != children[n]['id'] or label != row['selected'][n]
                or [node['props']['label'] for node in children] != row['selected']
                or context['spec']['root']['type'] != row['layout']
                or expected_catalog != catalog or context['outcome']['applied'] is not True
                or context['outcome']['state_code'] != goal
                or demo.classify(catalog, VALUES, record['result']) != goal
                or demo.execute(catalog, request['intent'], VALUES) != record['result']):
            raise ValueError('Unverified UI effect')
        live = demo.LedgerEffects([(session, record['signature'])], catalog=catalog,
                                  public_key=public, signer=demo.SIGNER)
        proofs.append((live, context['pending_action_event_id'], goal, request['intent']))
    return proofs


def active(proofs):
    return [i for i, pair in proofs.items() if len(pair) == 2 and all(
        live.suggest(live.catalog, goal) == intent for live, _, goal, intent in pair)]


def update(parent, rows, features, indices):
    if len(set(indices)) != len(indices) or any(
            type(i) is not int or not 0 <= i < len(rows) or rows[i]['split'] != 'feedback'
            for i in indices):
        raise ValueError('Unexpected correction')
    anchors = [i for i, row in enumerate(rows) if row['split'] == 'train']
    return pilot.heads.feedback_head(parent, features[anchors], features[indices], [rows[i] for i in indices])


def run(folder, out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    rows, x = pilot.load(folder)
    parent = pilot.train(rows, x, [])
    before, baseline = pilot.score(rows, x, parent)
    corrections = [i for i, row in enumerate(rows)
                   if row['split'] == 'feedback' and not pilot.match(row, before[i])]
    if len(corrections) < 2:
        raise ValueError('Need two or more corrections')
    effects = demo.restart()
    out.mkdir(parents=True, exist_ok=False)
    key = demo.Ed25519PrivateKey.generate()
    public = key.public_key()
    store = demo.open_state(out / 'ledger.json', demo.DIGEST)
    journal = [execute(store, key, i, rows[i], effects) for i in corrections]
    proofs = {i: verified(store, public, rows[i], i, entry)
              for i, entry in zip(corrections, journal, strict=True)}
    results = {}
    for stage, removed in [('learned', 0), ('partial', 1), ('withdrawn', len(corrections))]:
        for i in corrections[:removed]:
            live, action, _, _ = proofs[i][0]
            live.withdraw(action, key)
        store = demo.open_state(out / 'ledger.json', demo.DIGEST)
        proofs = {i: verified(store, public, rows[i], i, entry)
                  for i, entry in zip(corrections, journal, strict=True)}
        accepted = active(proofs)
        if accepted != corrections[removed:]:
            raise ValueError('Incorrect withdrawal scope')
        params = update(parent, rows, x, accepted)
        predictions, summary = pilot.score(rows, x, params)
        if not accepted and (predictions != before or set(parent) != set(params)
                             or any(not torch.equal(parent[k], params[k]) for k in parent)):
            raise ValueError('Rollback mismatch')
        if any((p['layout'] == 'text') != (b['layout'] == 'text')
               for p, b in zip(predictions, before, strict=True)):
            raise ValueError('Changed mode')
        path = out / (stage + '.pt')
        torch.save(params, path)
        results[stage] = dict(active=accepted, predictions=predictions, summary=summary,
                              head_sha256=sha256(path.read_bytes()).hexdigest(),
                              ledger_count=store.state.ledger_event_count, head=store.state.ledger_head_hash)
        print(stage, summary, flush=True)
    public_bytes = public.public_bytes(demo.Encoding.Raw, demo.PublicFormat.Raw)
    report = dict(format='spora-ui-pointer-feedback-v1', synthetic=True, journal=journal,
                  public_key=public_bytes.hex(), baseline=baseline, stages=results,
                  capture_sha256=sha256((folder / 'capture.pt').read_bytes()).hexdigest(),
                  scripts={Path(p).name: sha256(Path(p).read_bytes()).hexdigest()
                           for p in (__file__, pilot.__file__, pilot.heads.__file__, ui.__file__, demo.__file__)})
    with (out / 'result.json').open('x', encoding='utf-8') as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run(args.folder, args.out)
