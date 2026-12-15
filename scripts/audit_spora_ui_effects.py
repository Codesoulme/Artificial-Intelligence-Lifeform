"""Observe local SQLite query effects and rebuild the research index after restart."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from scripts.audit_spora_ui_resume import host, open_state
from spora.research_source_receipt import canonical_payload, create_ed25519_receipt
from spora.research_ui_effects import LedgerEffects, learn_effects, observation


SIGNER = 'sqlite-demo'
CATALOGS = {
    'sort-v1': (('方式甲', '方式乙'), ('DESC', 'ASC')),
    'filter-v1': (('方式甲', '方式乙'), ('<', '>')),
}
DIGEST = sha256(canonical_payload(CATALOGS)).hexdigest()


def execute(catalog, intent, values):
    op = CATALOGS[catalog][1][('option-0', 'option-1').index(intent)]
    db = sqlite3.connect(':memory:')
    try:
        db.execute('CREATE TABLE items (n INTEGER)')
        db.executemany('INSERT INTO items VALUES (?)', [(x,) for x in values])
        if catalog == 'sort-v1':
            rows = db.execute('SELECT n FROM items ORDER BY n ' + op)
        else:
            rows = db.execute('SELECT n FROM items WHERE n ' + op + ' 0')
        return [x for x, in rows]
    finally:
        db.close()


def classify(catalog, values, observed):
    if catalog == 'sort-v1':
        candidates = {'ascending': sorted(values), 'descending': sorted(values, reverse=True)}
    elif catalog == 'filter-v1':
        candidates = {'positive': [v for v in values if v > 0], 'negative': [v for v in values if v < 0]}
        observed = sorted(observed)
        candidates = {k: sorted(v) for k, v in candidates.items()}
    else:
        raise ValueError('Unknown catalog')
    matches = [name for name, result in candidates.items() if observed == result]
    if len(matches) != 1 or not observed:
        raise ValueError('Ambiguous effect')
    return matches[0]


def sign(session, catalog, key):
    return create_ed25519_receipt(canonical_payload(observation(session, catalog)).decode(),
                                  source_kind='tool_receipt', private_key=key, signer_id=SIGNER)


def collect(folder, *, withdraw=False):
    key = Ed25519PrivateKey.generate()
    signatures = {}
    for catalog, (buttons, _) in CATALOGS.items():
        for i, label in enumerate(buttons):
            instance = f'{catalog}-{i}'
            session = host.GenerativeUISession(open_state(folder / 'ledger.json', DIGEST))
            spec = host.reference(buttons, label)
            session.begin('隔离试验', spec, ui_instance_id=instance)
            if host.render_terminal_ui(spec) != f'[{label}]':
                raise ValueError('Render mismatch')
            session.render('terminal-markdown-v1')
            event = session.apply_action('control', 'change', ui_instance_id=instance,
                                         requires_outcome=True)
            intent = event['payload']['declared_payload']['intent']
            values = [3, -2, 1, 0, -5]
            actual = execute(catalog, intent, values)
            outcome = classify(catalog, values, actual)
            session.record_outcome(event['event_id'], applied=True, state_code=outcome)
            signatures[instance] = sign(session, catalog, key)
            if withdraw and i == 0:
                live = LedgerEffects([(session, signatures[instance])], catalog=catalog,
                                     public_key=key.public_key(), signer=SIGNER)
                if live.suggest(catalog, outcome) != intent:
                    raise ValueError('Missing initial effect')
                if catalog == 'sort-v1':
                    withdrawal = live.withdraw(event['event_id'], key)
                    if live.suggest(catalog, outcome) is not None:
                        raise ValueError('Stale effect after withdrawal')
    if withdraw:
        store = open_state(folder / 'ledger.json', DIGEST)
        with store._write_lock():
            store.state.compact_ledger(folder, max_active_events=4, keep_events=1)
            store._save()
        if any(e['event_id'] == withdrawal for e in store.state.ledger_events):
            raise ValueError('Withdrawal not archived')
    with (folder / 'receipts.json').open('x', encoding='utf-8') as file:
        json.dump(signatures, file)
    print(key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex())


def audit(folder, public_key, *, withdraw=False):
    store = open_state(folder / 'ledger.json', DIGEST)
    store.state.verify_event_ledger()
    signatures = json.loads((folder / 'receipts.json').read_bytes())
    reports = {}
    for catalog in CATALOGS:
        records = []
        for i in range(2):
            instance = f'{catalog}-{i}'
            session = host.GenerativeUISession.restore(store, instance)
            records.append((session, signatures[instance]))
        options = dict(catalog=catalog, public_key=public_key, signer=SIGNER)
        live = LedgerEffects(records, **options)
        effects = live.snapshot()
        actions = [s.current.pending_action_event_id for s, _ in records]
        removed = withdraw and catalog == 'sort-v1'
        if (len(effects.entries) != (1 if removed else 2) or learn_effects(records * 2, **options) != effects
                or learn_effects(records, revoked=actions, **options).entries
                or learn_effects(records, revoked=actions[1:], **options) != learn_effects(records[:1], **options)):
            raise ValueError('Failed replay or withdrawal')
        goals = ('ascending', 'descending') if catalog == 'sort-v1' else ('negative', 'positive')
        trials = []
        for goal in goals:
            intent = live.suggest(catalog, goal)
            if removed and goal == 'descending':
                if intent is not None:
                    raise ValueError('Withdrawn effect returned after restart')
                continue
            for values in ([6, -10, 4, -1], [-8, 0, 7, 7, 2], [90, -4, -4, 13, 0]):
                observed = execute(catalog, intent, values)
                actual = classify(catalog, values, observed)
                if actual != goal:
                    raise ValueError('Unexpected action effect')
                trials.append(dict(goal=goal, intent=intent, values=values, observed=observed))
        reports[catalog] = dict(effects=effects, trials=trials)
    if store.state.ledger_event_count != 16 + int(withdraw):
        raise ValueError('Unexpected ledger size')
    return reports


def restart(*, withdraw=False):
    with TemporaryDirectory() as directory:
        proc = subprocess.run([sys.executable, '-X', 'utf8', '-m', 'scripts.audit_spora_ui_effects',
                               directory, '--collect', *(['--withdraw'] if withdraw else [])],
                              check=True, stdout=subprocess.PIPE,
                              cwd=Path(__file__).resolve().parents[1], timeout=180)
        public_key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(proc.stdout.decode().strip()))
        return audit(Path(directory), public_key, withdraw=withdraw)


def run(output, *, withdraw=False):
    if output.exists():
        raise FileExistsError(output)
    result = restart(withdraw=withdraw)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(dict(format='spora-ui-effects-v3', synthetic=True, catalog_sha256=DIGEST,
                       archived_withdrawal=withdraw,
                       script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                       results=serializable(result)), file, indent=2)
    print({name: len(r['trials']) for name, r in result.items()})


def serializable(records):
    return {name: dict(effects=dict(record['effects'].entries), trials=record['trials'])
            for name, record in records.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--collect', action='store_true')
    parser.add_argument('--withdraw', action='store_true')
    args = parser.parse_args()
    if args.collect:
        collect(args.output, withdraw=args.withdraw)
    else:
        run(args.output, withdraw=args.withdraw)
