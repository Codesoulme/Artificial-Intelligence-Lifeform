"""Hold role edits fixed and cross matched attribution frames with two unrelated topics."""
import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import probe_spora_independent_roles as prior
from spora import research_role_routing as routing
from spora.event_ledger import canonical, digest

torch, read, save, sha = prior.torch, prior.read, prior.save, prior.sha
DATA = ROOT/'data/spora-role-routing-v1.json'
SOURCE = ROOT/'runs/research/spora-independent-roles-v1-20261215'
PIN = 'b6bce91555af80e53615b341df481c46cbbba1c0b5091015d9a5389186172be3'
TOPICS = ('住处', '职务')
GROUPS = ('agency', 'position')
METHODS = routing.RoleRouting.methods


def plan():
    if sha(SOURCE/'result.json') != PIN:
        raise ValueError('Historical readout changed')
    old = prior.plan()
    if (sha(SOURCE/'features.json') != read(SOURCE/'result.json')['manifest'] or
            old != read(SOURCE/'features.json')['plan'] or sha(SOURCE/'features.pt') != read(SOURCE/'features.json')['features']):
        raise ValueError('Previous encoding mismatch')
    return dict(prior=PIN, encoder=old, files={p.name: digest(p.read_bytes().replace(b'\r\n', b'\n'))
                for p in (DATA, Path(__file__), Path(routing.__file__))})


def cases(params):
    used = set(params[2]) | {t for group in prior.probe.source.dev.HEADERS for t in group}
    used.update(s for _, s, _ in prior.cases(params))
    for rows in read(prior.probe.source.DATA).values():
        for _, _, _, _, parts, _, _ in prior.probe.source.examples(rows):
            used.update(p.masked for p in parts)
    data = read(DATA)
    if tuple(data) != GROUPS:
        raise ValueError('Unexpected contrast groups')
    for group, triples in data.items():
        if len(triples) != 8:
            raise ValueError('Need eight independent frames')
        for topic in TOPICS:
            for triple in triples:
                if len(triple) != 3:
                    raise ValueError('Expected first, second and unresolved variants')
                for label, pattern in enumerate(triple):
                    text = pattern.replace('{}', topic)
                    if (pattern.count('{}') != 1 or text in used or text.count('甲') != 1 or text.count('乙') != 1
                            or text.index('甲') > text.index('乙')):
                        raise ValueError('Invalid or repeated example: '+text)
                    used.add(text)
                    yield group+topic, text, label


def summarize(records, frame_ids):
    labels = [y for y, _, _ in records]
    parent = [p for _, p, _ in records]
    result = dict(parent=parent, labels=labels, baseline=prior.metrics(labels, parent, parent))
    for method in METHODS:
        pred, votes, selected = (list(values) for values in zip(*(r[method] for _, _, r in records), strict=True))
        picks = [frame_ids[k] if k is not None else None for k in selected]
        counts = Counter(k for k in picks if k is not None)
        result[method] = dict(pred=pred, votes=votes, selected=picks, routed=sum(counts.values()),
                              peak=max(counts.values(), default=0), scores=prior.metrics(labels, pred, parent),
                              retrieval=prior.metrics(labels, votes, parent))
    return result


def paired(results, group):
    a, b = [results[group+topic] for topic in TOPICS]
    if a['labels'] != b['labels'] or a['labels'] != [0, 1, 2]*8:
        raise ValueError('Unpaired topic contrast')
    def stats(left, right):
        pairs = list(zip(left, right, a['labels'], strict=True))
        return dict(flips=sum(i != j for i, j, _ in pairs), both=sum(i == j == y for i, j, y in pairs),
                    complete=sum(all(i == j == y for i, j, y in pairs[n:n+3]) for n in range(0, 24, 3)))
    paired_scores = dict(parent=stats(a['parent'], b['parent']))
    for method in METHODS:
        left, right = a[method], b[method]
        paired_scores[method] = dict(**stats(left['pred'], right['pred']),
                                     route_flips=sum(x != y for x, y in zip(left['selected'], right['selected'], strict=True)))
    return paired_scores


def compare(params, examples, old, rows, words):
    frozen = read(SOURCE/'result.json')['steps']
    previous = torch.load(SOURCE/'features.pt', map_location='cpu', weights_only=True)
    tests = [(g, words[s], y) for g, s, y in rows]
    tests.extend((g, previous[s], y) for g, s, y in prior.cases(params))
    tests.extend(('old', x, y) for _, x, y in old)
    tests.extend(('anchors', x, i//10) for i, x in enumerate(params[1]))
    frame_ids = {row[1]: i for i, row in enumerate(examples)}
    model = prior.separate.IndependentRoles(*params)
    steps = []
    for (name, support), reference in zip(prior.history(prior.review.audit.tokenizer()), frozen, strict=True):
        model.refresh(support)
        if name != reference['name'] or prior.signature(model) != reference['units']:
            raise ValueError('Different parameters or feedback order')
        router = routing.RoleRouting(model)
        samples = [('seen', params[2][k], label) for k, (label, _) in support.items()]
        recorded = {}
        for group, x, y in tests + samples:
            recorded.setdefault(group, []).append((y, *router.read(x)))
        result = {group: summarize(records, frame_ids) for group, records in recorded.items()}
        for group, previous_result in reference['results'].items():
            expected = previous_result['predictions']
            if (result[group]['parent'] != expected['parent'] or result[group]['raw']['pred'] != expected['single']
                    or result[group]['raw']['votes'] != expected['nearest']):
                raise ValueError('Reference retrieval or scoring changed')
        if prior.signature(model) != reference['units']:
            raise ValueError('Read modified a unit')
        steps.append(dict(name=name, results=result, paired={g: paired(result, g) for g in GROUPS}))
    if (len(steps) != 28 or steps[0]['results'] != steps[-1]['results']
            or any(steps[12]['results'] != steps[i]['results'] for i in (13, 15))):
        raise ValueError('Failed rollback, renewal or preference control')
    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--encode', action='store_true')
    mode.add_argument('--evaluate', metavar='EXTRACTION_SHA256')
    mode.add_argument('--verify', metavar='RESULT_SHA256')
    args = parser.parse_args()
    torch.set_num_threads(2)
    root, binding = args.root, plan()
    params, examples, old = prior.probe.inputs()
    rows = list(cases(params))
    extraction, output = root/'extraction.json', root/'result.json'
    if args.encode:
        prior.encode(root, binding['encoder'], params, examples, rows)
        if plan() != binding:
            raise ValueError('New dataset or protocol changed')
        save(extraction, dict(plan=binding, features=sha(root/'features.json')))
        print('extraction', sha(extraction))
        return
    if args.verify and sha(output) != args.verify:
        raise ValueError('Changed report')
    expected = args.evaluate or read(output)['extraction']
    if (sha(extraction) != expected or read(extraction) != dict(plan=binding, features=sha(root/'features.json'))
            or read(root/'features.json')['features'] != sha(root/'features.pt')):
        raise ValueError('Changed extraction')
    words = torch.load(root/'features.pt', map_location='cpu', weights_only=True)
    if list(words) != [text for _, text, _ in rows]:
        raise ValueError('Wrong feature order')
    steps = compare(params, examples, old, rows, words)
    result = dict(extraction=expected, synthetic=True, publishable=False, steps=steps)
    if args.verify:
        if canonical(result) != canonical(read(output)):
            raise ValueError('Independent process disagrees')
    else:
        save(output, result)
    print(sha(output), len(steps), 'snapshots')
    for k, r in steps[12]['results'].items():
        print(k, r['baseline']['correct'], {m: r[m]['scores']['correct'] for m in METHODS})


if __name__ == '__main__':
    main()
