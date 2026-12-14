"""Historical topic removal with fixed weights, crossed role labels and unseen topics."""
import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_role_scores as source
from spora import research_role_subspace as study
from spora.event_ledger import canonical, digest

run, torch = source.run, source.torch
prior, sha, read, save = run.prior, run.sha, run.read, run.save
DATA = ROOT/'data/spora-role-subspace-v1.json'
CAL = ('住处', '职务', '电话', '学历')
TEST = ('住处', '职务', '籍贯', '年龄')
ARMS = ('local', 'search', 'residual', 'both', 'sham')


def plan():
    path = source.SOURCE
    previous = run.plan()
    if (sha(path/'result.json') != source.PIN or sha(path/'extraction.json') != read(path/'result.json')['extraction']
            or read(path/'extraction.json') != dict(plan=previous, features=sha(path/'features.json'))
            or sha(path/'features.pt') != read(path/'features.json')['features']):
        raise ValueError('Changed topic-routing history')
    return dict(parent=source.PIN, protocol=previous,
                files={p.name: digest(p.read_bytes().replace(b'\r\n', b'\n'))
                       for p in (DATA, Path(__file__), Path(study.__file__), Path(source.__file__))})


def cases(params):
    data = read(DATA)
    used = set(params[2]) | {s for g in prior.probe.source.dev.HEADERS for s in g}
    used.update(s for _, s, _ in prior.cases(params))
    used.update(s for _, s, _ in run.cases(params))
    for rows in read(prior.probe.source.DATA).values():
        for _, _, _, _, parts, _, _ in prior.probe.source.examples(rows):
            used.update(p.masked for p in parts)
    if len(data['calibration']) != 12 or len(data['test']) != 8 or any(len(t) != 3 for t in data['test']):
        raise ValueError('Unexpected contrast count')
    frames = [f for triple in data['test'] for f in triple]
    if len(set(frames + data['calibration'])) != 36:
        raise ValueError('Repeated frame')
    rows = [('cal', pattern, topic, None) for pattern in data['calibration'] for topic in CAL]
    rows += [(topic, frame, topic, i % 3) for topic in TEST for i, frame in enumerate(frames)]
    for group, pattern, topic, label in rows:
        text = pattern.replace('{}', topic)
        if (pattern.count('{}') != 1 or text in used or text.count('甲') != 1 or text.count('乙') != 1
                or text.index('甲') >= text.index('乙')):
            raise ValueError('Repeated or malformed input: '+text)
        used.add(text)
        yield group, text, label


def summarize(records, ids):
    labels, parents, choices = map(list, zip(*records, strict=True))
    result = dict(labels=labels, parent=parents, baseline=prior.metrics(labels, parents, parents))
    for method in ARMS:
        preds, votes, keys = map(list, zip(*(c[method] for c in choices), strict=True))
        picked = [ids[k] if k is not None else None for k in keys]
        counts = Counter(k for k in picked if k is not None)
        result[method] = dict(pred=preds, selected=picked, routed=sum(counts.values()),
                              peak=max(counts.values(), default=0), scores=prior.metrics(labels, preds, parents),
                              vote=prior.metrics(labels, votes, parents)['correct'])
    return result


def contrasts(results, topics):
    a, b = (results[t] for t in topics)
    if a['labels'] != b['labels'] or a['labels'] != [0, 1, 2]*8:
        raise ValueError('Unexpected label order')
    metrics = {}
    for method in ('parent', *ARMS):
        left, right = [r['parent'] if method == 'parent' else r[method]['pred'] for r in (a, b)]
        pairs = list(zip(left, right, a['labels'], strict=True))
        metrics[method] = dict(flips=sum(p != q for p, q, _ in pairs), both=sum(p == q == y for p, q, y in pairs),
                               roles=sum(seq[i:i+2] == [0, 1] for seq in (left, right) for i in range(0, 24, 3)),
                               complete=sum(all(p == q == y for p, q, y in pairs[i:i+3]) for i in range(0, 24, 3)))
        if method != 'parent':
            metrics[method]['switches'] = sum(p != q for p, q in zip(a[method]['selected'], b[method]['selected'], strict=True))
    return metrics


def evaluate(params, examples, old, rows, words):
    calibration = torch.stack([words[s] for g, s, _ in rows if g == 'cal']).reshape(12, 4, -1)
    space = study.TopicSpace(calibration)
    sham = study.TopicSpace(calibration, shuffle=True)
    tests = [(g, words[s], label) for g, s, label in rows if g != 'cal']
    for root, iterator in ((source.SOURCE, run.cases), (run.SOURCE, prior.cases)):
        previous = torch.load(root/'features.pt', weights_only=True, map_location='cpu')
        tests.extend((g, previous[s], label) for g, s, label in iterator(params))
    tests.extend(('old', x, y) for _, x, y in old)
    tests.extend(('anchors', x, i//10) for i, x in enumerate(params[1]))
    ids = {e[1]: i for i, e in enumerate(examples)}
    model = prior.separate.IndependentRoles(*params)
    history = read(source.SOURCE/'result.json')['steps']
    original = read(run.SOURCE/'result.json')['steps']
    steps = []
    for (name, support), ref, baseline in zip(prior.history(prior.review.audit.tokenizer()), history, original, strict=True):
        model.refresh(support)
        if name != ref['name'] or name != baseline['name'] or prior.signature(model) != baseline['units']:
            raise ValueError('Different support or parameter state')
        main, control = (study.ProjectedRoles(model, s) for s in (space, sham))
        records = {}
        for group, x, y in tests + [('seen', params[2][k], y) for k, (y, _) in support.items()]:
            parent, answers = main.read(x)
            answers['sham'] = control.read(x)[1]['both']
            records.setdefault(group, []).append((y, parent, answers))
        results = {g: summarize(records[g], ids) for g in records}
        for group, last in ref['results'].items():
            current = results[group]
            if (last['parent'] != current['parent'] or last['local']['pred'] != current['local']['pred']
                    or last['local']['selected'] != current['local']['selected']):
                raise ValueError('Historical control drift')
        if prior.signature(model) != baseline['units']:
            raise ValueError('Read changed weights')
        steps.append(dict(name=name, results=results, familiar=contrasts(results, TEST[:2]),
                          unseen=contrasts(results, TEST[2:])))
    if (len(steps) != 28 or steps[0]['results'] != steps[-1]['results']
            or any(steps[12]['results'] != steps[i]['results'] for i in (13, 15))):
        raise ValueError('Changed after rollback or identical renewal')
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
        prior.encode(root, binding['protocol']['encoder'], params, examples, rows)
        if plan() != binding:
            raise ValueError('Inputs changed during encoding')
        save(extraction, dict(plan=binding, features=sha(root/'features.json')))
        print('extraction', sha(extraction))
        return
    if args.verify and sha(output) != args.verify:
        raise ValueError('Unexpected report')
    expected = args.evaluate or read(output)['extraction']
    if (sha(extraction) != expected or read(extraction) != dict(plan=binding, features=sha(root/'features.json'))
            or sha(root/'features.pt') != read(root/'features.json')['features']):
        raise ValueError('Changed extraction')
    words = torch.load(root/'features.pt', map_location='cpu', weights_only=True)
    if list(words) != [text for _, text, _ in rows]:
        raise ValueError('Wrong input order')
    steps = evaluate(params, examples, old, rows, words)
    result = dict(extraction=expected, synthetic=True, publishable=False, steps=steps)
    if args.verify:
        if canonical(read(output)) != canonical(result):
            raise ValueError('Replay drift')
    else:
        save(output, result)
    print(sha(output), len(steps), 'states')
    for group, scores in steps[12]['results'].items():
        print(group, scores['baseline']['correct'], {m: scores[m]['scores']['correct'] for m in ARMS})


if __name__ == '__main__':
    main()
