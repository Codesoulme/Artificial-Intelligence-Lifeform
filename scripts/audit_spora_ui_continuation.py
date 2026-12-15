"""Compare full follow-ups under opposite signed histories in separate processes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from scripts import audit_spora_ui_action_channel as channel
from scripts import audit_spora_ui_compose as ui
from spora import research_ui_continuation as continuation
from spora import generative_ui_session, research_learned_revision_state, research_ui_effects
from spora.research_source_receipt import canonical_payload, create_ed25519_receipt, verify_receipt


demo = ui.demo
host = ui.host
digest = channel.audit.digest
VALUES = [0, 3, -2, 7, -9, 3]
NEXT = [-4, 5, 11, -1, 0, -4]
CATALOGS = ('AB', 'CD')
MODES = ('blind', 'history', 'relative')
SOURCES = (channel, continuation, ui, demo, generative_ui_session, research_learned_revision_state,
           research_ui_effects)
RELATIVE = (
    ('按刚才的来。', '这次换另一个。'),
    ('别换，还要上一种。', '不要刚才那种了，改成另一种。'),
    ('本来想换，想想还是照旧。', '本来想照旧，想想还是换一下。'),
    ('我说反了，别改。', '我说反了，换掉刚才那项。'),
)
ABSOLUTE = {
    'AB': (('小的在前，大的在后。', '大的在前，小的在后。'),
           ('刚才说要降序，改成升序。', '刚才说要升序，改成降序。')),
    'CD': (('只要比零大的那些。', '只要比零小的那些。'),
           ('刚才说只看负数，改成只看正数。', '刚才说只看正数，改成只看负数。')),
}


def cases():
    for codes in CATALOGS:
        for group, templates in [('relative', RELATIVE), ('absolute', ABSOLUTE[codes])]:
            for pair in templates:
                for old in range(2):
                    for meaning, question in enumerate(pair):
                        expected = old ^ meaning if group == 'relative' else meaning
                        yield dict(group=group, codes=codes, previous=codes[old], question=question,
                                   expected=codes[expected])


def click(session, code, values):
    action = session.apply_action(code, 'apply-' + code, ui_instance_id=session.current.ui_instance_id,
                                  requires_outcome=True)
    request = action['payload']['declared_payload']
    catalog = request['catalog']
    actual = demo.execute(catalog, request['intent'], values)
    effect = demo.classify(catalog, values, actual)
    if (catalog, effect) != ui.CATALOG[code][1:]:
        raise ValueError('Observed operation differs from control')
    session.record_outcome(action['event_id'], applied=True, state_code=effect)
    return actual


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=False)
    effects = demo.restart()
    key = demo.Ed25519PrivateKey.generate()
    roots = {}
    for codes in CATALOGS:
        for code in codes:
            path = folder / (code + '.json')
            session = host.GenerativeUISession(demo.open_state(path, demo.DIGEST))
            spec = ui.build(codes, effects)
            session.begin('两种方式都显示。', spec, ui_instance_id='initial')
            ui.render(codes, spec)
            session.render('terminal-markdown-v1')
            output = click(session, code, VALUES)
            roots[code] = dict(signature=demo.sign(session, ui.CATALOG[code][1], key),
                               digest=digest(path), output=output)
    body = dict(roots=roots, values=VALUES, synthetic=True, catalog=demo.DIGEST)
    signature = create_ed25519_receipt(canonical_payload(body).decode(), source_kind='tool_receipt',
                                       signer_id=demo.SIGNER, private_key=key)
    raw = key.public_key().public_bytes(demo.Encoding.Raw, demo.PublicFormat.Raw)
    (folder / 'roots.json').write_bytes(canonical_payload(dict(body=body, signature=signature, public=raw.hex())))


def load_roots(folder):
    data = json.loads((folder / 'roots.json').read_bytes())
    public = demo.Ed25519PublicKey.from_public_bytes(bytes.fromhex(data['public']))
    body = data['body']
    if (not verify_receipt(data['signature'], canonical_payload(body).decode(), public_key=public,
                           expected_signer_id=demo.SIGNER, expected_source_kind='tool_receipt')
            or body['synthetic'] is not True or body['values'] != VALUES or body['catalog'] != demo.DIGEST
            or set(body['roots']) != set(ui.CATALOG)):
        raise ValueError('Invalid root attestation')
    roots = {}
    for code, entry in body['roots'].items():
        path = folder / (code + '.json')
        if digest(path) != entry['digest']:
            raise ValueError('Modified root ledger')
        roots[code] = restore(path, code, entry, public)
    return roots, body['roots'], public


def restore(path, code, entry, public):
    session = continuation.VerifiedContinuation.restore(
        demo.open_state(path, demo.DIGEST), 'initial', entry['signature'], catalog=ui.CATALOG[code][1],
        public_key=public, signer=demo.SIGNER)
    if (session.session.current.pending_action['node_id'] != code or session.effect != ui.CATALOG[code][2]
            or demo.classify(session.catalog, VALUES, entry['output']) != session.effect):
        raise ValueError('Wrong prior action')
    return session


def prompts(codes, previous_effect, question, mode):
    names = [ui.CATALOG[c][0] for c in codes]
    previous = [ui.CATALOG[c][2] for c in codes].index(previous_effect)
    for i, name in enumerate(names):
        if mode == 'blind':
            prefix = f'操作：{name}'
        elif mode == 'history':
            prefix = f'上次操作：{names[previous]}\n本次操作：{name}'
        elif mode == 'relative':
            change = '保留上次的操作' if i == previous else '换成另一种操作'
            prefix = f'上次操作：{names[previous]}\n本次操作：{name}，{change}'
        else:
            raise ValueError('Unknown variant')
        yield prefix + '\n用户的说法：', question


def decisions(scores, rows):
    if scores.shape != (len(rows), 2) or not torch.isfinite(scores).all() or (scores > 0).any():
        raise ValueError('Invalid full-request scores')
    return [r['codes'][int(v.argmax())] if v[0] != v[1] else None
            for r, v in zip(rows, scores, strict=True)]


def summarize(rows, predictions):
    if len(rows) != len(predictions) or len(rows) % 4:
        raise ValueError('Incomplete histories')
    results = {}
    for start in range(0, len(rows), 4):
        group = rows[start:start+4]
        if ([r['previous'] for r in group] != [c for c in group[0]['codes'] for _ in range(2)]
                or [r['question'] for r in group[:2]] != [r['question'] for r in group[2:]]
                or len({(r['group'], r['codes']) for r in group}) != 1):
            raise ValueError('Unpaired histories')
        count = results.setdefault(group[0]['group'], dict(n=0, exact=0, histories=0, opposite=0, all_four=0))
        correct = [r['expected'] == predictions[start+j] for j, r in enumerate(group)]
        count['n'] += 4
        count['exact'] += sum(correct)
        count['histories'] += sum(correct[j] and correct[j+2] for j in (0, 1))
        count['opposite'] += sum(correct[j] and correct[j+1] for j in (0, 2))
        count['all_four'] += all(correct)
    return results


def infer(folder):
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha

    if (folder / 'scores.json').exists():
        raise FileExistsError(folder / 'scores.json')
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Backbone mismatch')
    roots, _, _ = load_roots(folder)
    rows = list(cases())
    texts = [p for mode in MODES for r in rows
             for p in prompts(r['codes'], roots[r['previous']].effect, r['question'], mode)]
    start = perf_counter()
    raw = channel.collect(texts)
    elapsed = perf_counter() - start
    result = dict(format='spora-ui-continuation-v1', synthetic=True, base=WEIGHT_SHA,
                  roots=digest(folder / 'roots.json'), scores=raw, elapsed=elapsed,
                  prompts=channel.choice.pilot.fingerprint(texts),
                  scripts={Path(m.__file__).name: digest(Path(m.__file__)) for m in SOURCES},
                  script=digest(Path(__file__)))
    with (folder / 'scores.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, allow_nan=False)
    print(len(texts), round(elapsed, 2))
    for mode, scores in zip(MODES, torch.tensor(raw, dtype=torch.double).reshape(len(MODES), -1, 2), strict=True):
        print(mode, summarize(rows, decisions(scores, rows)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    (prepare if args.prepare else infer)(args.folder)
