"""Compare source-triggered role repair with stale weights and row deletion on frozen features."""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_number_transfer as prior
from spora import research_grounded_roles as grounded
from spora.research_bitemporal_repair import RepairBook
from spora.research_daily_counts import count_field
from spora.research_ttt_ntp import LowRankFastWeight

study, receipt, audit, torch = prior.study, prior.receipt, prior.audit, prior.torch
DAYS = receipt.DAYS
UNITS = {'小陶': '把', '小甘': '双', '小俞': '个', '小梅': '张'}


def fixture(rows, events=None):
    # New simulated authorizations; none of the old experiment's revoked grants are imported.
    book = RepairBook(receipt.distinct)
    examples = [r for r in rows if r['group'] in ('alpha', 'beta')]
    scopes = [(r['name'], ('identifier', count_field(UNITS[r['name']]), 'unspecified')[r['label']])
              for r in examples]
    expected, live = {}, []

    def add(name, i, action, **kwargs):
        source = {'report': 'user_statement', 'review': 'user_confirmation'}.get(action, 'user_undo')
        book.submit(name, *scopes[i], DAYS[1], action=action, source=source, **kwargs)
        expected[name] = tuple(live)

    for i, row in enumerate(examples):
        for j, value in enumerate(row['pair']):
            add(f'{i}:{j}', i, 'report', effective=DAYS[j], value=value)
        live.append(i)
        add(f'confirm:{i}', i, 'review', target=f'{i}:1', basis=f'{i}:0', signal='change')
    add('backfill', 1, 'report', effective='2026-01-29', value='7')
    live.remove(1)
    add('correct', 1, 'report', effective=DAYS[1], value='0')
    add('restore-value', 1, 'report', effective=DAYS[1], value=examples[1]['pair'][1])
    live.remove(0)
    add('withdraw-first', 0, 'withdraw', target='0:0')
    add('resubmit-first', 0, 'report', effective=DAYS[0], value=examples[0]['pair'][0])
    live.remove(2)
    add('withdraw-second', 2, 'withdraw', target='2:1')
    for i in range(3, 6):
        live.remove(i)
        add(f'revoke:{i}', i, 'revoke', target=f'confirm:{i}')
    for i in range(6, 12):
        live.remove(i)
        add(f'drop:{i}', i, 'withdraw', target=f'{i}:1')

    planned = book.ledger.ledger_events
    if events is None:
        events = planned
    elif [(e['event_id'], e['payload']) for e in events] != [(e['event_id'], e['payload']) for e in planned]:
        raise ValueError('Changed experiment schedule')
    book = RepairBook.replay(events, receipt.distinct)
    pins = {e['event_id']: e['event_hash'] for e in events}
    grants = [grounded.RoleGrant(pins[f'confirm:{i}'], *scopes[i], DAYS, (f'{i}:0', f'{i}:1'),
                                 tuple(r['pair']), r['question'], r['label'], 'synthetic_role_confirmation')
              for i, r in enumerate(examples)]
    return book, grants, expected


def restore():
    obj = audit.pinned_json(prior.SOURCE/'result.json', prior.PIN)
    path = prior.SOURCE/'state.pt'
    if audit.sha(path) != obj['state']:
        raise ValueError('Changed feature artifact')
    rows = study.cases()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    if study.bindings(rows, list(receipt.prompts(tok, rows, True))) != obj['bindings']:
        raise ValueError('Changed feature inputs')
    tensors = torch.load(path, weights_only=True, map_location='cpu')
    vectors = tensors.pop('vectors')
    scores, weights = study.evaluate(rows, vectors, obj['events'])
    if (obj['results'] != scores or weights.keys() != tensors.keys()
            or any(not torch.equal(v, tensors[k]) for k, v in weights.items())):
        raise ValueError('Source replay drift')
    return rows, vectors, tensors


def signature(reader):
    arrays = [] if reader.bank is None else [reader.bank.keys, reader.bank.values, reader.keys, reader.labels]
    return [audit.digest(x.contiguous().numpy().tobytes()) for x in arrays]


def evaluate(rows, vectors, tensors, events=None):
    book, grants, expected = fixture(rows, events)
    events = book.ledger.ledger_events
    words = {r['question']: x for r, x in zip(rows, vectors, strict=True)}
    anchors = torch.stack([words[r['question']] for r in rows if r['group'] == 'anchor'])
    tests = [r for r in rows if r['group'] in ('first', 'second')]
    examples = [r for r in rows if r['group'] in ('alpha', 'beta')]

    def fit(support):
        return study.learning.LocalRoles(tensors['0.refit'], anchors, words, support)

    def predictions(reader):
        return [reader.read(words[r['question']]) for r in tests]

    live = grounded.GroundedRoles(tensors['0.refit'], anchors, words, grants)
    queries = [words[r['question']] for r in tests]
    steps, stale = [], None
    for n, event in enumerate(events, 1):
        pin, name = event['event_hash'], event['event_id']
        historical = live.read_batch(book, queries, through_hash=pin)
        prefix = RepairBook.replay(events[:n], receipt.distinct, mode='full')
        before = live.builds
        latest = live.read_batch(prefix, queries)
        support = latest['support']
        keep = expected[name]
        oracle = {examples[i]['question']: (examples[i]['label'], (grants[i].review_hash,)) for i in keep}
        if list(support.items()) != list(oracle.items()) or latest != historical:
            raise ValueError(f'Wrong evidence set at {name}')
        reader = live._reader
        clean = fit(oracle)
        actual = latest['predictions']
        if signature(reader) != signature(clean) or actual != predictions(clean):
            raise ValueError('Not equal to clean retraining')
        if reader.bank is not None and reader.bank.read(anchors).abs().max().item() > 1e-4:
            raise ValueError('Anchor drift')
        if name in ('confirm:11', 'revoke:5'):
            old = 2 if name == 'confirm:11' else 3
            if any(not torch.equal(getattr(reader.bank, k), tensors[f'{old}.{k}']) for k in ('keys', 'values')):
                raise ValueError('Mismatch with independent historical parameter snapshot')
        step = dict(event=name, active=list(keep), rebuilt=live.builds != before, state=signature(reader),
                    predictions=[p['local'] for p in actual], local=study.score(tests, actual, 'local'),
                    nearest=study.score(tests, actual, 'nearest'))
        if name == 'confirm:11':
            stale = reader
            baseline = actual
        if stale is not None:
            naive = fit(support)
            if keep:
                naive.bank = LowRankFastWeight(stale.bank.keys[list(keep)], stale.bank.values[list(keep)])
            def changes(preds):
                return sum(a['local'] != b['local'] for a, b in zip(actual, preds, strict=True))
            step.update(stale_disagreements=changes(baseline), deletion_disagreements=changes(predictions(naive)),
                        deletion_exact=signature(reader) == signature(naive))
        steps.append(step)
    if steps[0]['predictions'] != steps[-1]['predictions'] or steps[-1]['state']:
        raise ValueError('Incomplete rollback')
    return dict(events=events, grants=[asdict(g) for g in grants], steps=steps)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--verify', metavar='SHA256')
    args = cli.parse_args()
    torch.set_num_threads(2)
    path = args.root/'result.json'
    saved = audit.pinned_json(path, args.verify) if args.verify else None
    sources = [Path(__file__), Path(grounded.__file__), Path(prior.__file__)] + [
        ROOT/'spora'/f'research_{key}.py' for key in ('daily_counts', 'count_status', 'bitemporal_repair',
                                                     'revision_state', 'revision_ledger', 'version_timeline')]
    binding = {p.name: audit.digest(p.read_bytes().replace(b'\r\n', b'\n')) for p in sources}
    result = evaluate(*restore(), events=saved['events'] if saved else None)
    result.update(sources=binding, parent=prior.PIN, synthetic=True, publishable=False)
    if saved is None:
        args.root.mkdir(exist_ok=False)
        receipt.readout.short.save(path, result)
    elif audit.canonical(saved) != audit.canonical(result):
        raise ValueError('Replay mismatch')
    print(audit.sha(path))
    for s in result['steps']:
        if 'deletion_exact' in s or s['event'] == '0:0':
            print(s['event'], len(s['active']), s['local']['correct'], s['nearest']['correct'],
                  s.get('stale_disagreements'), s.get('deletion_disagreements'), s.get('deletion_exact'))


if __name__ == '__main__':
    main()
