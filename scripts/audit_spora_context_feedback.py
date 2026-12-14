"""Use one synthetic confirmation per alpha subject; beta is only evaluated, never fit."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_context_evidence as study
from scripts.run_spora_revision_pairs import read, save, file_sha256
from spora import research_context_evidence as probe
from spora.research_bitemporal_repair import RepairBook
from spora.research_revision_ledger import verify_ledger_segments, write_ledger_segment
import torch


DEV = ROOT / 'runs/research/spora-context-dev-v1-20261214'
TEST = ROOT / 'runs/research/spora-context-transfer-v1-20261214'
DEV_PIN = '2aeca671426c69fdc554c3df45a393ffa553125a0468b7ade89449ab19dddde3'
DATA_PIN = 'd049774b048ed3618b6a33295562d778a6d643e73faee5e26fb8da64f9408483'


def selected(cases, records):
    # Fixed before reading any predictions: balanced within field, no failure selection.
    for i, ((name, field, a, b, notes), row) in enumerate(zip(cases, records, strict=True)):
        label = ('alias', 'change')[i % 2]
        current, scores = row[notes[label]]
        yield (name, field, a, b), probe.shift(current, row['blank'][0]), scores, label


def refit(book, parent, samples):
    xs = list(parent['examples'])
    ys = [probe.LABELS[j] for j in parent['classes']]
    for i, ((name, field, a, b), vector, _, _) in enumerate(samples):
        first, last = book.view(name, field)
        if (first.value, last.value, last.basis) != (a, b, first.event):
            raise ValueError('Unbound sample')
        if last.review == f'confirm:{i}':
            xs.append(vector)
            ys.append(last.signal)
    return probe.fit(torch.stack(xs), ys)


def score(cases, records, head):
    rows = {k: [] for k in ('learned', 'nearest')}
    for (*_, notes), row in zip(cases, records, strict=True):
        predictions = {t: probe.predict(head, probe.shift(row[t][0], row['blank'][0]), row[t][1])
                       for t in sorted(notes.values())}
        for arm in rows:
            rows[arm].append({k: predictions[t][arm] for k,t in notes.items()})
    return rows


def run(root):
    if file_sha256(DEV / 'result.json') != DEV_PIN or file_sha256(study.TEST) != DATA_PIN:
        raise ValueError('Frozen experiment changed')
    result = read(TEST / 'result.json')
    if (result['training'] or result['features'] != file_sha256(TEST / 'features.json')
            or result['predictions'] != file_sha256(TEST / 'predictions.json')
            or file_sha256(DEV / 'head.pt') != read(DEV / 'result.json')['head']):
        raise ValueError('Incomplete first pass')
    inputs = read(TEST / 'features.json')['inputs']
    if inputs['parent'] != DEV_PIN or inputs['test'] != DATA_PIN or inputs['protocol'] != study.bind():
        raise ValueError('Incorrect inputs')
    head = study.dated.audit.load(DEV / 'head.pt')
    cases = read(study.TEST)
    records = study.load(TEST, inputs)
    samples = list(selected(cases['alpha'], records['alpha']))
    frozen = {tuple(key): probe.predict(head, x, logits)['learned'] for key,x,logits,_ in samples}
    def scorer(key, a, b):
        return frozen[*key, a, b]
    book = RepairBook(scorer)
    for i, ((name, field, a, b), _, _, _) in enumerate(samples):
        book.submit(f'a:{i}', name, field, '2025-07-09', action='report', source='user_statement',
                    effective='2025-07-01', value=a)
        book.submit(f'b:{i}', name, field, '2025-07-09', action='report', source='user_statement',
                    effective='2025-07-02', value=b)
    for i, ((name, field, _, _), _, _, label) in enumerate(samples):
        book.submit(f'confirm:{i}', name, field, '2025-07-10', action='review', source='user_confirmation',
                    basis=f'a:{i}', target=f'b:{i}', signal=label)
    root.mkdir(exist_ok=False)
    first = write_ledger_segment(root, book.ledger.ledger_events)
    book = RepairBook.replay(verify_ledger_segments([first], root)['events'], scorer)
    updated = refit(book, head, samples)
    direct = sum(book.view(n, f)[1].signal == y for (n,f,_,_),_,_,y in samples)
    for i, ((name, field, _, _), _, _, _) in enumerate(samples):
        book.submit(f'remove:{i}', name, field, '2025-07-11', action='revoke', source='user_undo',
                    target=f'confirm:{i}')
    second = write_ledger_segment(root, book.ledger.ledger_events[first['count']:], start_version=first['count'],
        initial_parent_hash=first['head_hash'], initial_parent_event_id=first['last_event_id'])
    restored = RepairBook.replay(verify_ledger_segments([first,second], root)['events'], scorer, mode='full')
    rolled = refit(restored, head, samples)
    if any(not torch.equal(head[k], x) for k,x in rolled.items()) or len(updated['classes']) != 32:
        raise ValueError('Feedback replay or rollback drift')
    for (name, field, a, b), _, _, label in samples:
        if (restored.view(name, field, known_by='2025-07-09')[1].signal != frozen[name,field,a,b]
                or restored.view(name, field, known_by='2025-07-10')[1].signal != label
                or restored.view(name, field)[1].signal != 'uncertain'):
            raise ValueError('Temporal evidence drift')
    before = read(TEST / 'predictions.json')['beta']
    after = score(cases['beta'], records['beta'], updated)
    baseline = score(cases['beta'], records['beta'], rolled)
    summary = {}
    for arm, post in after.items():
        if before[arm] != baseline[arm]:
            raise ValueError('Frozen predictions changed')
        pairs = [(a[k] == k, b[k] == k) for a,b in zip(before[arm],post,strict=True) for k in probe.LABELS]
        summary[arm] = dict(before=probe.metrics(before[arm]), after=probe.metrics(post),
                            gained=sum(not a and b for a,b in pairs), lost=sum(a and not b for a,b in pairs))
    save(root / 'result.json', dict(script=file_sha256(__file__), parent=file_sha256(TEST/'result.json'),
         first_correct=sum(frozen[key]==y for key,_,_,y in samples), after_confirmation=direct,
         segments=[first,second], exact_parameter_rollback=True, beta=summary, predictions=after,
         synthetic=True, publishable=False))
    print('direct',direct,'beta',summary)


if __name__ == '__main__':
    torch.set_num_threads(2)
    run(Path(sys.argv[1]).resolve())
