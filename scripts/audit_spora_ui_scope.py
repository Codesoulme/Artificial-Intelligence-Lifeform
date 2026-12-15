"""Compare local, shared and history-sensitive UI choices with signed experience replay."""

import argparse
import json
from pathlib import Path

import torch

from scripts import capture_spora_ui_scope as challenge
from scripts import capture_spora_ui_revisions as revisions
from scripts import verify_spora_ui_single_feedback as verifier
from spora import research_ui_scope as scope


single = challenge.single
study = single.study
digest = study.digest
METHODS = ('local', 'pooled', 'routed', 'transfer')


def learn_router(folder):
    # Recheck the signed old effects, the script fingerprints and their original feature capture.
    study.evaluate(folder, verify=True)
    rows = study.groups()['practice']
    actions = study.labels(folder, rows)
    data = torch.load(folder / 'transitions.pt', map_location='cpu', weights_only=True)
    vectors = dict(zip(data['texts'], data['features'], strict=True))
    examples = [(study.inputs(row), row['codes'].index(row['previous']), row['codes'].index(action))
                for row, action in zip(rows, actions, strict=True)]
    return scope.fit_routers(examples, vectors)


def cases(relative, absolute):
    result = []
    for kind, pairs in [('relative', relative), ('absolute', absolute)]:
        for pair in pairs:
            for p in (0, 1):
                for j, q in enumerate(pair):
                    result.append(dict(kind=kind, previous=p, question=q,
                                       expected=(p ^ j) if kind == 'relative' else j))
    return result


def evaluate(model, vectors, rows, method):
    outcomes = []
    for row in rows:
        query = row['question']
        previous = single.EFFECTS[row['previous']]
        answer = model.choose(previous, query, vectors[query], method)
        value = None if answer is None else single.execute(single.EFFECTS.index(answer), [8, -10, 22, 0])
        outcomes.append(dict(choice=answer, output=value, correct=value == (-10, 22)[row['expected']]))
    scores = {}
    for kind in ('relative', 'absolute'):
        group = [v for r, v in zip(rows, outcomes, strict=True) if r['kind'] == kind]
        scores[kind] = dict(exact=sum(r['correct'] for r in group), n=len(group),
                            abstain=sum(r['choice'] is None for r in group),
                            complete=sum(all(r['correct'] for r in group[i:i+4]) for i in range(0, len(group), 4)))
    return dict(outputs=outcomes, summary=scores)


def stage_model(folder, stage, vectors, router):
    base = folder / 'snapshots'
    report = json.loads((base / 'report.json').read_bytes())
    keys = [single.demo.Ed25519PublicKey.from_public_bytes(bytes.fromhex(v)) for v in report['public']]
    live = single.learner(*keys)
    store = single.demo.open_state(base / (stage + '.json'), single.VERSION)
    scoped = scope.ScopedActions(live, store, vectors, router)
    if live.head != report['states'][stage]['head']:
        raise ValueError('Unexpected scope ledger')
    return scoped


def run(old, source, folder, fresh, verify):
    torch.set_num_threads(1)
    verifier.verify(source)
    router = learn_router(old)
    vectors = single.features(source, False)
    vectors.update(challenge.features(folder))
    vectors.update(challenge.features(fresh, questions=revisions.texts()))
    sets = dict(prior=cases(single.TEST[:3], single.TEST[3:]),
                held=cases(challenge.RELATIVE, challenge.ABSOLUTE),
                revisions=cases(revisions.RELATIVE, revisions.ABSOLUTE))
    previous = json.loads((source / 'snapshots' / 'report.json').read_bytes())['states']
    results = {}
    for stage in single.STAGES:
        model = stage_model(source, stage, vectors, router)
        results[stage] = {}
        for split, rows in sets.items():
            outputs = {method: evaluate(model, vectors, rows, method) for method in METHODS}
            base = outputs['local']['outputs']
            if split == 'prior' and [p['choice'] for p in base] != [
                    p['choice'] for p in previous[stage]['rows']]:
                raise ValueError('Local regression mismatch')
            for method, result in outputs.items():
                changed = [(i, p['correct']) for i, (b, p) in enumerate(zip(base, result['outputs'], strict=True))
                           if p['correct'] != b['correct']]
                result['fixed'] = [i for i, good in changed if good]
                result['lost'] = [i for i, good in changed if not good]
                if stage == 'full':
                    print(split, method, result['summary'], 'fixed', result['fixed'], 'lost', result['lost'])
            results[stage][split] = outputs
        for p, q, _ in single.TRAIN:
            ref = single.EFFECTS[p]
            local = model.choose(ref, q, vectors[q], 'local')
            if ((ref, q) in model.model.blocked or any(
                    item.question == q for item in model.model.examples.get(ref, []))):
                if any(model.choose(ref, q, vectors[q], method) != local for method in METHODS):
                    raise ValueError('Changed conflict or known action')
    if results['empty'] != results['withdrawn'] or results['full'] != results['resolved']:
        raise ValueError('Shared behavior survived withdrawal')
    paths = [Path(p) for p in (__file__, challenge.__file__, revisions.__file__, scope.__file__,
                              verifier.__file__, Path(scope.__file__).with_name('research_ui_pointers.py'))]
    paths.extend([folder / 'scope.pt', source / 'snapshots' / 'report.json', old / 'learning' / 'learning.json'])
    report = dict(format='spora-ui-scope-v2', synthetic=True, results=results, cases=sets,
                  revision_features=digest(fresh / 'scope.pt'),
                  files={p.name: digest(p) for p in paths},
                  routes={q: [r.sign(v) for r in router] for q, v in vectors.items()})
    path = fresh / 'scope-replay.json'
    if verify:
        if json.loads(path.read_bytes()) != report:
            raise ValueError('Scope replay mismatch')
    else:
        with path.open('xb') as stream:
            stream.write(single.feedback.canonical_payload(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('old', 'source', 'folder', 'fresh'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.old, args.source, args.folder, args.fresh, args.verify)
