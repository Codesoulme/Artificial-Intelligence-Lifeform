"""Separate first exposure, scoped recall and feedback deletion in three processes."""

import argparse
from collections import Counter
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_feedback_restart as prior
from scripts import audit_spora_feedback_learning as learning
from scripts.run_spora_revision_pairs import file_sha256, journal_path, read, save
from spora.language_training import atomic_save
from spora.research_revision_ledger import verify_ledger_segments
from spora.research_scoped_alias import ScopedAliasTrace
import torch


DATA = ROOT / 'data/spora-scoped-alias-v1.json'
GROUPS = ('first', 'second')
ARMS = ('frozen', 'retrieval', 'parameters', 'combined')
suite = learning.source.suite


def bindings():
    if len(list(prior.cases())) != 112:
        raise ValueError('Missing frozen parent cases')
    files = [DATA, Path(__file__), Path(prior.__file__), ROOT / 'spora/research_scoped_alias.py',
             ROOT / 'spora/research_relation_admission.py', ROOT / 'spora/research_revision_state.py']
    return {str(p): file_sha256(p) for p in files} | {'previous': prior.PIN}


def partitions():
    old = learning.source.partitions()
    used = {v for rows in old.values() for _, a, b, _ in rows for v in (a, b)}
    used.update(v for _, _, a, b, _ in learning.source.probe.signal.cases() for v in (a, b))
    data = read(DATA)
    if data['scope'] != 'synthetic_only':
        raise ValueError('Only isolated examples')
    result = {}
    for group in GROUPS:
        triples = data[group]
        values = {v for _, *names in triples for v in names}
        if (len(values) != 36 or values & used or not all(v.strip() for v in values)
                or Counter(r[0] for r in triples) != {'residence': 6, 'occupation': 6}):
            raise ValueError('Overlapping or incomplete triads')
        used.update(values)
        result[group] = [(field, a, v, label) for field, a, b, c in triples
                         for v, label in ((b, 'alias'), (c, 'change'))]
    return old, result


def support(old):
    for group in learning.ROUNDS:
        for i, row in enumerate(old[group]):
            yield f'{group}:{i}', row


def teach(trace, key, row):
    field, before, after, label = row
    trace.submit(key + ':base', key, field, source='user_statement', action='observe', value=before)
    trace.submit(key + ':proposal', key, field, source='document', action='observe',
                 value=after, reference=key + ':base')
    trace.submit(key + ':review', key, field, source='user_confirmation', reference=key + ':proposal',
                 action='confirm_alias' if label == 'alias' else 'confirm')


def active_support(trace, old):
    kept = set()
    for key, (field, a, b, label) in support(old):
        base, proposal, review = (key + suffix for suffix in (':base', ':proposal', ':review'))
        if (trace.receipts[base][0]['value'] != a or trace.receipts[proposal][0]['value'] != b
                or trace.receipts[review][0]['reference'] != proposal):
            raise ValueError('Support does not match its source')
        if label == 'alias' and trace.evidence(key, field, b) == review:
            kept.add(key)
        elif label == 'change' and trace.current(key, field).event == review:
            kept.add(key)
    return kept


def fit(old, heads, keep):
    examples = {f: [] for f in learning.FIELDS}
    for group in learning.ROUNDS:
        for i, (row, x) in enumerate(zip(old[group], learning.tensor(group, old[group]), strict=True)):
            if f'{group}:{i}' in keep:
                examples[row[0]].append((x, row[-1]))
    anchor = learning.tensor('anchor', old['anchor'])
    fixed = {f: torch.stack([x for row, x in zip(old['anchor'], anchor, strict=True) if row[0] == f])
             for f in learning.FIELDS}
    return learning.fit(heads, fixed, examples, 'protected')


def check_equal(first, second):
    for f in learning.FIELDS:
        if not all(torch.equal(first[f][k], second[f][k]) for k in ('keys', 'values')):
            raise ValueError('Residual differs from counterfactual')


def predict(rows, features, heads, packet):
    banks = {f: learning.LowRankFastWeight(**v) for f, v in packet.items()}
    return learning.predict(rows, features, heads, banks)


def score(group, rows, features, heads, packet, trace):
    parent = predict(rows, features, heads, {})
    learned = predict(rows, features, heads, packet)
    results, details = {}, {}
    for arm in ARMS:
        answers = []
        for i, ((field, a, b, _), raw) in enumerate(zip(rows, learned if arm in ARMS[2:] else parent, strict=True)):
            key = f'{group}:{i // 2}'
            link = None
            if arm in ('retrieval', 'combined') and trace and trace.current(key, field):
                if trace.current(key, field).value != a:
                    raise ValueError('Wrong version')
                link = trace.evidence(key, field, b)
            answers.append({'decision': 'alias' if link else raw['decision'], 'evidence': link,
                            'raw': raw['decision'], 'margin': raw['margin']})
        results[arm] = learning.metrics(rows, parent, answers) | {
            'deferred': sum(r['decision'] == 'uncertain' for r in answers),
            'retrieved': sum(r['evidence'] is not None for r in answers)}
        details[arm] = answers
    return results, details


def extract(root, fresh):
    profile = root / 'isolated.pt'
    shutil.copyfile(suite.PARENT_PROFILE, profile)
    shutil.copyfile(suite.PARENT_JOURNAL, journal_path(profile))
    chat = suite.load_chat(profile)
    torch.cuda.reset_peak_memory_stats()
    for group, rows in fresh.items():
        matrix = torch.stack([learning.source.probe.feature(chat, f, a, b) for f, a, b, _ in rows])
        if not torch.allclose(matrix.norm(dim=1), torch.ones(len(rows)), atol=1e-5):
            raise ValueError('Invalid fresh features')
        atomic_save(matrix, root / (group + '.pt'))
        print('Encoded', group, len(rows), flush=True)
    if (chat.state.structured_text.revision != 3 or file_sha256(profile) != suite.FROZEN[suite.PARENT_PROFILE]
            or file_sha256(journal_path(profile)) != suite.FROZEN[suite.PARENT_JOURNAL]):
        raise ValueError('Isolation failed')
    return torch.cuda.max_memory_allocated()


def prepare(root, inputs, old, fresh, heads):
    root.mkdir(exist_ok=False)
    trace = ScopedAliasTrace()
    for key, row in support(old):
        teach(trace, key, row)
    packet = fit(old, heads, active_support(trace, old))
    path = prior.SOURCE / 'feedback2-protected.pt'
    if file_sha256(path) != read(prior.SOURCE / 'manifest.json')['artifacts'][path.stem]:
        raise ValueError('Wrong residual')
    check_equal(packet, torch.load(path, map_location='cpu', weights_only=True)['banks'])
    peak = extract(root, fresh)
    stats, details = {}, {}
    for g, rows in fresh.items():
        stats[g], details[g] = score(g, rows, torch.load(root / (g + '.pt'), weights_only=True), heads, packet, trace)
    for g in ('regression', 'transfer'):
        stats[g], details[g] = score(g, old[g], learning.tensor(g, old[g]), heads, packet, trace)
    save(root / 'unseen.json', details)
    # Only after freezing all first-exposure decisions, add evidence for the recall condition.
    for g, rows in fresh.items():
        for i, row in enumerate(rows[::2]):
            key = f'{g}:{i}'
            teach(trace, key, row)
            trace.submit(key + ':otherbase', key + ':other', row[0], source='user_statement',
                         action='observe', value=row[1])
    segment = prior.append(root, trace.ledger.ledger_events)
    if inputs != bindings():
        raise ValueError('Inputs changed')
    save(root / 'initial.json', {'inputs': inputs, 'segments': [segment], 'stats': stats, 'peak_gpu_bytes': peak,
         'features': {g: file_sha256(root / (g + '.pt')) for g in GROUPS}, 'unseen': file_sha256(root / 'unseen.json'),
         'synthetic': True, 'publishable': False})
    print('First exposure', stats, flush=True)


def revoke(trace, key, field):
    if trace.submit(key + ':withdraw', key, field, source='user_undo', action='revoke_alias',
                    reference=key + ':review') != 'revoked':
        raise ValueError('Missing evidence to revoke')


def replay(root, inputs, old, fresh, heads, *, final):
    start = read(root / 'initial.json')
    if start['inputs'] != inputs or start['unseen'] != file_sha256(root / 'unseen.json'):
        raise ValueError('First exposure changed')
    segments = start['segments']
    if final:
        prior_run = read(root / 'recalled.json')
        if (prior_run['parent'] != file_sha256(root / 'initial.json') or
                prior_run['filtered'] != file_sha256(root / 'filtered.pt') or
                prior_run['recall'] != file_sha256(root / 'recall.json')):
            raise ValueError('Recall chain changed')
        segments.append(prior_run['segment'])
    trace = ScopedAliasTrace.replay(verify_ledger_segments(segments, root)['events'])
    offset = trace.ledger.ledger_event_count
    full = {k for k, _ in support(old)}
    removed = {k for k, row in support(old) if k.startswith('feedback1:') and row[-1] == 'alias'}
    original = fit(old, heads, full)
    if active_support(trace, old) != (full - removed if final else full):
        raise ValueError('Unexpected supervision after restart')
    clean = fit(old, heads, full - removed)
    if final:
        saved = torch.load(root / 'filtered.pt', weights_only=True, map_location='cpu')
        check_equal(saved, clean)
        check_equal(saved, fit(old, heads, active_support(trace, old)))
    unseen = read(root / 'unseen.json')
    stats, details, deltas = {}, {}, {}
    for g, rows in fresh.items():
        path = root / (g + '.pt')
        if file_sha256(path) != start['features'][g]:
            raise ValueError('Feature drift')
        matrix = torch.load(path, weights_only=True, map_location='cpu')
        stats[g], details[g] = score(g, rows, matrix, heads, original, trace)
        for arm in ARMS:
            for i, (current, before) in enumerate(zip(details[g][arm], unseen[g][arm], strict=True)):
                expected = None if final or i % 2 or arm in ('frozen', 'parameters') else f'{g}:{i // 2}:review'
                if current != (dict(before, evidence=expected, decision='alias') if expected else before):
                    raise ValueError('Evidence leaked or was not recalled')
        for i, (field, a, b, _) in enumerate(rows[::2]):
            key = f'{g}:{i}'
            if (trace.current(key + ':other', field).value != a or trace.evidence(key + ':other', field, b)
                    or len(trace.history[key, field]) != 1):
                raise ValueError('Cross-subject or false version')
            if not final and trace.submit(key + ':different', key + ':other', field, source='user_statement',
                                          action='observe', value=b, reference=key + ':otherbase') != 'pending':
                raise ValueError('Other subject inherited alias')
            if final:
                if trace.submit(key + ':late', key, field, source='user_confirmation', action='confirm_alias',
                                reference=key + ':proposal') != 'unmatched':
                    raise ValueError('Late confirmation revived evidence')
                if trace.submit(key + ':again', key, field, source='user_statement', action='observe',
                                value=b, reference=key + ':base') != 'pending':
                    raise ValueError('Revoked evidence still used')
            else:
                if trace.submit(key + ':repeat', key, field, source='user_statement', action='observe',
                                value=b, reference=key + ':base') != 'known_alias':
                    raise ValueError('Confirmed alias not recognized')
                revoke(trace, key, field)
        if final:
            deltas[g] = difference(rows, matrix, heads, original, saved)
    if not final:
        for key, (field, *_) in support(old):
            if key in removed:
                revoke(trace, key, field)
        kept = active_support(trace, old)
        if kept != full - removed:
            raise ValueError('Wrong effective supervision')
        atomic_save(fit(old, heads, kept), root / 'filtered.pt')
        save(root / 'recall.json', details)
        save(root / 'recalled.json', {'parent': file_sha256(root / 'initial.json'), 'stats': stats,
             'segment': prior.append(root, trace.ledger.ledger_events[offset:]), 'removed': sorted(removed),
             'filtered': file_sha256(root / 'filtered.pt'), 'recall': file_sha256(root / 'recall.json')})
        print('Recall', stats)
        return
    for g in ('feedback1', 'feedback2', 'regression', 'transfer'):
        deltas[g] = difference(old[g], learning.tensor(g, old[g]), heads, original, saved)
    original_stats = start['stats']
    passed = all(original_stats[g]['combined']['correct'] > original_stats[g]['retrieval']['correct']
                 and not original_stats[g]['combined']['false_changes'] for g in GROUPS)
    passed = passed and not any(s['combined']['lost'] for s in original_stats.values())
    trace.ledger.verify_event_ledger()
    save(root / 'verified.json', {'parent': file_sha256(root / 'recalled.json'), 'synthetic': True,
         'publishable': False, 'parameter_screen_pass': passed, 'withdrawn_retrieval': stats,
         'post_checks': prior.append(root, trace.ledger.ledger_events[offset:]), 'filtered_exact': True,
         'parameter_deletion': deltas, 'retained_support': sorted(active_support(trace, old))})
    print('Parameter screen', passed, 'filtered vs stale', deltas)


def difference(rows, matrix, heads, original, filtered):
    a, b = [predict(rows, matrix, heads, bank) for bank in (original, filtered)]
    return learning.metrics(rows, a, b) | {
        'decisions_changed': sum(x['decision'] != y['decision'] for x, y in zip(a, b, strict=True)),
        'margins_changed': sum(x['margin'] != y['margin'] for x, y in zip(a, b, strict=True))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('stage', choices=('prepare', 'recall', 'verify'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = args.output.resolve()
    inputs = bindings()
    old, fresh = partitions()
    heads = torch.load(learning.HEAD, map_location='cpu', weights_only=True)
    if args.stage == 'prepare':
        prepare(root, inputs, old, fresh, heads)
    else:
        replay(root, inputs, old, fresh, heads, final=args.stage == 'verify')
