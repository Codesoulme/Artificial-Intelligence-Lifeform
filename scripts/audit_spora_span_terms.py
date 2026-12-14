"""Post-hoc missing-evidence intervention and replay of six synthetic term confirmations."""
import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import probe_spora_role_spans as probe
from spora import research_span_terms as terms
from spora.research_scoped_alias import ScopedAliasTrace

PIN = '4fc1212a75c31fcc604acfeae731dd740171dd36ed95782edbd722bb46e3cf6a'
sha, read, digest = probe.sha, probe.read, probe.digest


def catalog(data):
    trace = ScopedAliasTrace()
    for domain in data['domains']:
        scope = domain['name']
        for i, (term, alias) in enumerate(domain['terms']):
            key = f'{scope}:{i}'
            if (trace.submit(key, key, scope, source='user_statement', action='observe', value=term) != 'initial'
                    or trace.submit(key+':offer', key, scope, source='user_statement', action='observe',
                                    value=alias, reference=key) != 'pending'):
                raise ValueError('Unexpected initial catalog')
    for action, source, suffix, target, status in (
            ('confirm_alias', 'user_confirmation', ':accept', ':offer', 'linked'),
            ('revoke_alias', 'user_undo', ':remove', ':accept', 'revoked')):
        for entity, relation in list(trace.history):
            if trace.submit(entity+suffix, entity, relation, source=source, action=action,
                            reference=entity+target) != status:
                raise ValueError('Unexpected term decision')
    return list(trace.ledger.ledger_events)


def snapshots(events):
    if len(events) != 24:
        raise ValueError('Expected six initial, proposed, accepted and revoked terms')
    return tuple(ScopedAliasTrace.replay(events[:n]) for n in (12, 18, 24))


def audit(root, events):
    output = root/'result.json'
    if sha(output) != PIN:
        raise ValueError('Unexpected span report')
    original = read(output)
    if (sha(root/'manifest.json') != original['manifest'] or
            read(root/'manifest.json') != dict(plan=probe.plan(), features=sha(root/'features.json'))
            or sha(root/'features.pt') != read(root/'features.json')['features']):
        raise ValueError('Changed extraction')
    samples, rows, _ = probe.inputs()
    vectors = probe.torch.load(root/'features.pt', weights_only=True, map_location='cpu')
    head = probe.study.fit(samples, vectors)
    traces = snapshots(events)
    summary = {'exact': Counter(), 'alias': Counter()}
    offsets = Counter()
    decisions = []
    for r in rows[144:]:
        domain, _, _, style = r.group.split(':')
        counts = summary[style]
        old = original['records'][r.group][offsets[r.group]]
        offsets[r.group] += 1
        full = probe.study.inspect(r.record, r.query, r.names, vectors, head)
        if (old['record'] != digest(r.record.encode()) or old['query'] != r.query or
                old['spans'] != full['spans'] or old['picks'] != full['picks'] or
                (r.label, r.span) != (old['gold'], old['gold_span'])):
            raise ValueError('Changed original retrieval')
        fragments = [s for _, _, s in probe.study.spans(r.record)]
        reduced = '，'.join(s for i, s in enumerate(fragments) if i != r.span)
        removed = probe.study.inspect(reduced, r.query, r.names, vectors, head)
        counts['total'] += 1
        for key, pos in removed['picks'].items():
            counts[key+'_unsupported'] += int(pos is not None)
            counts[key+'_person'] += int(pos is not None and probe.winner(removed['spans'][pos]) in (0, 1))
        before, active, after = [terms.locate(t, domain, r.record, r.query) for t in traces]
        if before != after or (style == 'alias') != (before is None):
            raise ValueError('Revocation or proposal isolation failed')
        if terms.locate(traces[1], domain, reduced, r.query) is not None:
            raise ValueError('Deleted source still selected')
        if terms.locate(traces[1], 'other', r.record, r.query) is not None:
            raise ValueError('Cross-scope term')
        if active is None or active.index != r.span or (style == 'alias') != bool(active.review):
            raise ValueError('Missing or ungrounded reviewed lookup')
        selected = full['spans'][active.index]
        if (active.start, active.stop) != (selected['start'], selected['stop']):
            raise ValueError('Different original span')
        pred = probe.winner(selected)
        counts['before'] += int(before is not None)
        counts['located'] += 1
        counts['correct'] += int(pred == r.label)
        counts['wrong_person'] += int(pred in (0, 1) and pred != r.label)
        counts['after'] += int(after is not None)
        decisions.append(dict(source=old['record'], query=r.query, link=asdict(active), prediction=pred))
    paths = (Path(__file__), Path(terms.__file__), ROOT/'spora/research_scoped_alias.py',
             ROOT/'spora/research_relation_admission.py')
    return dict(source=PIN, summary={k: dict(v) for k, v in summary.items()}, decisions=decisions,
                files={p.name: digest(p.read_bytes().replace(b'\r\n', b'\n')) for p in paths},
                events=events, synthetic=True, publishable=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--verify')
    args = parser.parse_args()
    probe.torch.set_num_threads(2)
    path = args.output or args.root/'terms.json'
    if args.verify and sha(path) != args.verify:
        raise ValueError('Wrong review record')
    events = read(path)['events'] if args.verify else catalog(read(probe.DATA))
    report = audit(args.root, events)
    if args.verify:
        if read(path) != report:
            raise ValueError('Term replay drift')
    else:
        probe.save(path, report)
    print(sha(path), report['summary'])
