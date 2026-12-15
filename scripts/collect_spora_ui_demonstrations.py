"""Observe SQLite text operations in synthetic UI sessions and sign their actual input/output."""

import argparse
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
import sqlite3

from scripts import audit_spora_ui_effects as demo
from spora import research_ui_demonstrations as examples


# Each control input gives the same output for both actions.
CATALOGS = {
    'letters': (('大写', '小写'), ('SELECT upper(?)', 'SELECT lower(?)'), 'mIx', '103'),
    'edges': (('取开头两位', '取末尾两位'), ('SELECT substr(?,1,2)', 'SELECT substr(?,-2)'), 'xYzK', 'abab'),
    'marks': (('替换横线', '替换斜线'), ("SELECT replace(?, '-', '_')", "SELECT replace(?, '/', '_')"),
              'j-k/l', 'j.k.l'),
}
VERSION = sha256(demo.canonical_payload(CATALOGS)).hexdigest()


def execute(catalog, i, text):
    if type(i) is not int or i not in (0, 1):
        raise ValueError('Invalid button')
    with closing(sqlite3.connect(':memory:')) as db:
        return db.execute(CATALOGS[catalog][1][i], (text,)).fetchone()[0]


def record(store, key, name, source, index):
    labels = CATALOGS[name][0]
    label = labels[index]
    root = f'{name}-{index}'
    session = demo.host.GenerativeUISession(store)
    spec = demo.host.reference(labels, label)
    session.begin(source, spec, ui_instance_id=root)
    if demo.host.render_terminal_ui(spec) != f'[{label}]':
        raise ValueError('Incorrect display')
    session.render('terminal-markdown-v1')
    action = session.apply_action('control', 'change', ui_instance_id=root, requires_outcome=True)
    intent = action['payload']['declared_payload']['intent']
    button = ('option-0', 'option-1').index(intent)
    if button != index:
        raise ValueError('Incorrect operation')
    sample = examples.Example(name, intent, label, source, execute(name, button, source))
    session.record_outcome(action['event_id'], applied=True, state_code=sample.state_code())
    return dict(root=root, example=asdict(sample), receipt=demo.sign(session, name, key))


def restore(folder, mode, name, manifest):
    public = demo.Ed25519PublicKey.from_public_bytes(bytes.fromhex(manifest['public']))
    base = 'observed' if mode == 'withdrawn' else mode
    records = manifest[base][name]
    store = demo.open_state(folder / (mode + '.json'), VERSION)
    return examples.Demonstrations(store, name, records, public_key=public, signer=demo.SIGNER)


def collect(folder):
    folder.mkdir(parents=True, exist_ok=False)
    key = demo.Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes(demo.Encoding.Raw, demo.PublicFormat.Raw).hex()
    manifest = dict(public=public, observed={}, neutral={}, version=VERSION)
    for mode, n in [('observed', 2), ('neutral', 3)]:
        store = demo.open_state(folder / (mode + '.json'), VERSION)
        for name, config in CATALOGS.items():
            manifest[mode][name] = [record(store, key, name, config[n], i) for i in range(2)]
    copyfile(folder / 'observed.json', folder / 'withdrawn.json')
    for name in CATALOGS:
        pair = restore(folder, 'withdrawn', name, manifest)
        session = demo.host.GenerativeUISession.restore(pair.effects.store, name + '-0')
        pair.effects.withdraw(session.current.pending_action_event_id, key)
        if pair.active():
            raise ValueError('Evidence survived withdrawal')
    with (folder / 'examples.json').open('xb') as stream:
        stream.write(demo.canonical_payload(manifest))


def replay(folder):
    manifest = json.loads((folder / 'examples.json').read_bytes())
    if manifest['version'] != VERSION:
        raise ValueError('Catalog version changed')
    result = {}
    for name, config in CATALOGS.items():
        result[name] = {}
        for mode, n in [('observed', 2), ('neutral', 3), ('withdrawn', 2)]:
            active = restore(folder, mode, name, manifest).active()
            if mode == 'withdrawn':
                if active:
                    raise ValueError('Withdrawal missing')
                continue
            if len(active) != 2 or (active[0].result == active[1].result) != (mode == 'neutral'):
                raise ValueError('Invalid comparison')
            for i, sample in enumerate(active):
                if (sample.source != config[n] or sample.label != config[0][i]
                        or sample.result != execute(name, i, sample.source)):
                    raise ValueError('Non-reproducible effect')
            result[name][mode] = active
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    collect(args.folder)
    print(list(replay(args.folder)))
