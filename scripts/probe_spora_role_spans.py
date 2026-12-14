"""Separate attribution, evidence retrieval and temporal visibility in controlled records."""
import argparse
from dataclasses import dataclass
from datetime import date
from itertools import permutations, product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import probe_spora_role_evidence as previous
from spora import research_role_spans as study
from spora.event_ledger import digest
from spora.research_context_evidence import Note

prior, sha, read, save, torch = previous.prior, previous.sha, previous.read, previous.save, previous.torch
SOURCE = ROOT/'runs/research/spora-role-evidence-v1-20261215'
PIN = 'a7afc1a5c54574dedaa9d964e5c17c5ccdf0e7f3d95d1ef2df221e2646c89172'
DATA = ROOT/'data/spora-role-spans-v1.json'


def plan():
    if (sha(SOURCE/'result.json') != PIN or sha(SOURCE/'manifest.json') != read(SOURCE/'result.json')['manifest']
            or read(SOURCE/'manifest.json') != dict(plan=previous.plan(), features=sha(SOURCE/'features.json'))
            or sha(SOURCE/'features.pt') != read(SOURCE/'features.json')['features']):
        raise ValueError('Changed source')
    paths = [DATA, Path(__file__), Path(study.__file__), *(ROOT/'spora'/f'research_{name}.py'
             for name in ('clause_actions', 'clause_intent', 'version_timeline', 'context_evidence'))]
    return dict(source=PIN, encoder=prior.plan(), files={p.name: digest(p.read_bytes().replace(b'\r\n', b'\n'))
                                                        for p in paths})


@dataclass(frozen=True)
class Case:
    group: str
    names: tuple
    record: str
    query: str
    whole: str
    span: int
    label: int


def legacy():
    raw = read(previous.DATA)
    for name in ('spare', 'shared'):
        for frame in raw[name]:
            for i, (text, y) in enumerate(previous.study.contrasts([frame])):
                record, _ = text.split('。')
                query = frame[2][i//6]
                pos, = [j for j, (_, _, s) in enumerate(study.spans(record)) if query in s]
                label = study.BOTH if y == 2 and name == 'shared' else y
                yield Case('old_'+name, tuple(frame[1]), record, query, text, pos, label)


def fresh(data):
    for domain in data['domains']:
        names = tuple(domain['names'])
        terms = domain['terms']
        if len(terms) != 3 or len({s for pair in terms for s in pair}) != 6:
            raise ValueError('Expected three distinct pairs')
        for pronoun, kind, shift, alias, query in product(range(2), ('empty', 'both'), range(3), range(2), range(3)):
            refs = ('前者', '后者') if pronoun else names
            slots = [(shift+i) % 3 for i in range(3)]
            group = ':'.join((domain['name'], kind, ('names', 'relative')[pronoun], ('exact', 'alias')[alias]))
            for order in permutations(range(3)):
                pieces = [domain['one'].format(who=refs[i], item=terms[order[i]][0]) for i in range(2)]
                pieces.append(domain[kind].format(item=terms[order[2]][0]))
                record = '，'.join(pieces[i] for i in slots)
                focus = terms[query][alias]
                if len(list(study.spans(record))) != 3 or (alias and focus in record):
                    raise ValueError('Unexpected segmentation or literal alias')
                owner = order.index(query)
                gold = study.BOTH if owner == 2 and kind == 'both' else owner
                whole = '甲、乙：' + study.mask(record, names) + '。' + focus + '归谁？'
                yield Case(group, names, record, focus, whole, slots.index(owner), gold)


def inputs():
    data = read(DATA)
    samples = [(s, y) for y, rows in enumerate(data['train']) for s in rows]
    rows = list(legacy()) + list(fresh(data))
    if len(rows) != 1008 or len({(r.names, r.record, r.query) for r in rows}) != len(rows):
        raise ValueError('Duplicate or incomplete records')
    train = {s for s, _ in samples}
    if len(train) != len(samples):
        raise ValueError('Duplicate calibration')
    words = dict.fromkeys(s for s, _ in samples)
    for r in rows:
        words.update(dict.fromkeys((r.whole, r.query, *study.windows(r.query))))
        for _, _, s in study.spans(r.record):
            masked = study.mask(s, r.names)
            if masked in train:
                raise ValueError('Calibration overlaps with test clause')
            words.update(dict.fromkeys((s, masked, *study.windows(s))))
    return samples, rows, list(words)


def summarize(items):
    result = {}
    for method in ('whole', 'literal_names', 'literal', 'pooled', 'local', 'oracle'):
        choices = [row['pred'][method] for row in items]
        gold = [row['gold'] for row in items]
        correct = [a == b for a, b in zip(choices, gold, strict=True)]
        coarse = [a is not None and min(a, 2) == min(b, 2) for a, b in zip(choices, gold, strict=True)]
        result[method] = dict(correct=sum(correct) if method != 'whole' else None,
                              coarse=sum(coarse), missing=choices.count(None),
                              six=sum(all(coarse[i:i+6]) for i in range(0, len(items), 6)),
                              wrong_person=sum(a in (0, 1) and b != a for a, b in zip(choices, gold)),
                              strict_six=sum(all(correct[i:i+6]) for i in range(0, len(items), 6))
                              if method != 'whole' else None)
    for method in ('literal', 'pooled', 'local'):
        result[method]['located'] = sum(r['picks'][method] == r['gold_span'] for r in items)
        result[method]['grounded'] = sum(r['picks'][method] == r['gold_span'] and r['pred'][method] == r['gold']
                                         for r in items)
    return result


def temporal(rows, vectors, head):
    scope = ('synthetic', 'two', 'role', 'lookup')
    days = [date(2026, 1, i) for i in range(1, 6)]
    checks = []
    for start in range(144, len(rows), 6):
        block = rows[start:start+6]
        # Change assignments twice with the same focus. The correction arrives one day late.
        versions = [next(r for r in block if min(r.label, 2) == y) for y in range(3)]
        notes = [Note(scope, days[0], days[0], versions[0].record),
                 Note(scope, days[1], days[2], versions[1].record),
                 Note(scope, days[1], days[3], versions[2].record, days[4])]
        for a, k, expected in ((1, 0, 0), (1, 2, 1), (1, 3, 2), (1, 4, None), (0, 4, 0)):
            selected = study.current(notes, scope, as_of=days[a], known_by=days[k])
            if selected != (None if expected is None else (expected, versions[expected].record)):
                raise ValueError('Time boundary drift')
            if selected is None:
                checks.append(None)
                continue
            index, text = selected
            r = versions[index]
            result = study.inspect(text, r.query, r.names, vectors, head)
            pos = result['picks']['local']
            checks.append(dict(version=index, located=pos == r.span,
                               right=pos == r.span and winner(result['spans'][pos]) == r.label))
    return checks


def winner(span):
    return study.unique(span['roles'])


def evaluate(samples, rows, vectors, parent):
    head = study.fit(samples, vectors)
    old = read(SOURCE/'result.json')['report']
    records = {}
    for r in rows:
        details = study.inspect(r.record, r.query, r.names, vectors, head)
        spans = details['spans']
        pred = {k: None if i is None else winner(spans[i]) for k, i in details['picks'].items()}
        literal = details['picks']['literal']
        pred['literal_names'] = None if literal is None else spans[literal]['explicit']
        pred['whole'] = int((vectors[r.whole] @ parent).argmax())
        pred['oracle'] = winner(spans[r.span])
        records.setdefault(r.group, []).append(dict(**details, pred=pred, gold=r.label, gold_span=r.span,
                                                     record=digest(r.record.encode()), query=r.query))
    for g in ('spare', 'shared'):
        if [r['pred']['whole'] for r in records['old_'+g]] != old[g]['parent']['pred']:
            raise ValueError('Whole-sentence control drift')
    summary = {g: summarize(records[g]) for g in ('old_spare', 'old_shared')}
    for key in ('exact', 'alias', 'names', 'relative', 'empty', 'both'):
        summary[key] = summarize([row for g, values in records.items() if key in g.split(':') for row in values])
    return dict(records=records, summary=summary, timeline=temporal(rows, vectors, head),
                weights=[digest(t.numpy().tobytes()) for t in head], synthetic=True, publishable=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--encode', action='store_true')
    mode.add_argument('--evaluate')
    mode.add_argument('--verify')
    args = parser.parse_args()
    torch.set_num_threads(2)
    root, binding = args.root, plan()
    samples, rows, words = inputs()
    params, examples, _ = prior.probe.inputs()
    manifest, output = root/'manifest.json', root/'result.json'
    if args.encode:
        if root.exists():
            raise FileExistsError(root)
        print('Encoding', len(words), 'inputs', flush=True)
        prior.encode(root, binding['encoder'], params, examples, [('span', s, None) for s in words])
        if binding != plan():
            raise ValueError('Changed protocol')
        save(manifest, dict(plan=binding, features=sha(root/'features.json')))
        print(sha(manifest))
        return
    if args.verify and sha(output) != args.verify:
        raise ValueError('Unrecognized result')
    pin = args.evaluate or read(output)['manifest']
    if (sha(manifest) != pin or read(manifest) != dict(plan=binding, features=sha(root/'features.json'))
            or sha(root/'features.pt') != read(root/'features.json')['features']):
        raise ValueError('Changed inputs')
    vectors = torch.load(root/'features.pt', weights_only=True, map_location='cpu')
    if list(vectors) != words:
        raise ValueError('Changed feature order')
    result = evaluate(samples, rows, vectors, params[0])
    result['manifest'] = pin
    if args.verify:
        if read(output) != result:
            raise ValueError('Result drift')
    else:
        save(output, result)
    print(sha(output))
    for g, report in result['summary'].items():
        print(g, {k: (v.get('located'), v['correct'], v['coarse'], v['six']) for k, v in report.items()})


if __name__ == '__main__':
    main()
