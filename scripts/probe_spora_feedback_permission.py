"""Exercise revocation on a sealed synthetic CLI fixture, never on the owner's journal."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_feedback_permission as audit
from scripts.verify_spora_generation_trace import check_seal, Ed25519PrivateKey, Encoding, PublicFormat
from spora.event_ledger import canonical, digest, EventLedger
from spora.generation_trace import witness_value
from spora.value_experience import ValueExperienceStore

permission = audit.permission
SOURCE = ROOT/'runs/research/spora-trace-witness-v1-20261214/isolated.jsonl'
PIN = '7e48375c9070f77e94b176b0bfacca5116bc76022c47b5ecd2b36f23c59f0fa6'
TRACE = '.generation.sqlite3'
OBSERVATIONS = (
    (0, 'feedback', '不对，测试记录应为甲。'),
    (1, 'feedback', '很好，测试中喜欢简短的表达。'),
    (0, 'feedback', '错了，测试记录应为乙。'),
    (0, 'outcome', '模拟后果：复核完成。'),
)
# Number of additional observations, number of decisions, active decision indices.
STEPS = ((0, 0, []), (1, 0, []), (1, 1, [0]), (2, 2, [0, 1]), (3, 2, [1]),
         (3, 3, [1, 2]), (4, 3, [1, 2]), (4, 4, [1, 2, 3]), (4, 5, [1, 3]),
         (4, 6, [3]), (4, 7, []))
DECISIONS = ((0, 'correction', 'allow', None), (1, 'preference', 'allow', None),
             (2, 'correction', 'replace', 0), (3, 'outcome', 'allow', None),
             (2, 'correction', 'withdraw', 2), (1, 'preference', 'withdraw', 1),
             (3, 'outcome', 'withdraw', 3))


def populate(journal, tok, original):
    trace = journal.with_suffix(TRACE)
    audit.copy_ledger(SOURCE.with_suffix(TRACE), trace)
    journal.write_bytes(SOURCE.read_bytes())
    if audit.verified_index(journal, tok)[0] != original:
        raise ValueError('Not the original fixture')
    store = ValueExperienceStore(journal, before_append=lambda event: witness_value(trace, journal, event))
    ids = [e['id'] for e in store.load_events() if e['kind'] == 'value_experience']
    for i, kind, text in OBSERVATIONS:
        if kind == 'feedback':
            store.record_feedback(ids[i], text)
        else:
            store.record_outcome(ids[i], 'success', source='user', text=text)


def exercise(journal, tok, original, saved):
    snapshot, index = audit.verified_index(journal, tok, expected_head=saved['trace'] if saved else None)
    with EventLedger.open(journal.with_suffix(TRACE)) as ledger:
        ledger.verify()
        events = ledger.events()
    if (len(events) != original['events']+4 or events[original['events']-1]['event_hash'] != original['head_hash']
            or events[-1]['event_hash'] != snapshot['head_hash'] or not journal.read_bytes().startswith(SOURCE.read_bytes())):
        raise ValueError('Changed history')
    items = list(index.values())
    if len(items) != 5 or items[0].reviewable or not all(e.reviewable for e in items[1:]):
        raise ValueError('Unexpected evidence')
    key = None if saved else Ed25519PrivateKey.generate()
    public = audit.Ed25519PublicKey.from_public_bytes(bytes.fromhex(saved['public'])) if saved else key.public_key()
    decisions, pins, dependencies = [], [], []
    for j, (i, scope, action, prior) in enumerate(DECISIONS):
        evidence = items[i+1]
        body = permission.statement(evidence, scope, action, parent=pins[-1] if pins else '',
                                    previous=pins[prior] if prior is not None else None)
        entry = saved['decisions'][j] if saved else permission.sign(body, key)
        if entry['body'] != body:
            raise ValueError('Unexpected decision')
        decisions.append(entry)
        pins.append(permission.fingerprint(entry))
        dependencies.append((pins[-1], evidence.observation, scope))
    checks = []
    for visible, count, expected in STEPS:
        prefix = {e.observation: e for e in items[:visible+1]}
        active = permission.replay(prefix, decisions[:count], trusted_key=public,
                                   expected_head=pins[count-1] if count else '')
        if set(active) != {pins[i] for i in expected}:
            raise ValueError('Unexpected permission state')
        checks.append(dict(active=expected, initial_pair=permission.supported(active, dependencies[:2]),
                           revised_pair=permission.supported(active, dependencies[2:4])))
    if ([i for i, c in enumerate(checks) if c['initial_pair']] != [3]
            or [i for i, c in enumerate(checks) if c['revised_pair']] != [7]):
        raise ValueError('Stale derived candidate')
    return dict(synthetic=True, publishable=False, trace=snapshot['head_hash'], journal=snapshot['journal_sha256'],
                public=public.public_bytes(Encoding.Raw, PublicFormat.Raw).hex(), head=pins[-1],
                decisions=decisions, checks=checks)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--verify', metavar='RESULT_SHA256')
    args = cli.parse_args()
    path, journal = args.root/'result.json', args.root/'isolated.jsonl'
    tok = audit.tokenizer()
    original, _ = audit.verified_index(SOURCE, tok)
    check_seal(original, json.loads(SOURCE.with_name('witness.json').read_bytes()), PIN)
    saved = None
    if args.verify:
        raw = path.read_bytes()
        if digest(raw) != args.verify:
            raise ValueError('Changed probe result')
        saved = json.loads(raw)
    else:
        args.root.mkdir(exist_ok=False)
        populate(journal, tok, original)
    result = exercise(journal, tok, original, saved)
    sources = [Path(__file__), Path(audit.__file__), Path(permission.__file__), ROOT/'spora/value_experience.py',
               ROOT/'scripts/verify_spora_generation_trace.py', ROOT/'spora/generation_trace.py', ROOT/'spora/event_ledger.py']
    result['sources'] = {p.name: digest(p.read_bytes().replace(b'\r\n', b'\n')) for p in sources}
    if args.verify:
        if canonical(result) != canonical(saved):
            raise ValueError('Probe replay drift')
    else:
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(canonical(result)+'\n')
    print(digest(path.read_bytes()), 'isolated counts:', [len(s['active']) for s in result['checks']])


if __name__ == '__main__':
    main()
