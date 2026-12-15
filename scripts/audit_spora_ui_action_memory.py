"""Compare remembered action phrases with parameter updates on verified synthetic prefixes."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from scripts import capture_spora_ui_action_memory as capture
from spora import research_ui_action_memory as memory


spoken = capture.spoken
pilot = capture.pilot
audit = spoken.audit


def observations(journal):
    # Called only after checking signatures, both outcomes and the ledger boundaries.
    result = {}
    for entry in journal:
        body = entry['body']
        row = body['target']
        if (row['split'] != 'feedback' or tuple(row['labels']) != pilot.SQL
                or body['case'] in result or len(set(row['selected'])) != 2):
            raise ValueError('Invalid correction source')
        result[body['case']] = tuple(zip(capture.split(row['question']), row['selected'], strict=True))
    return result


def ridge(index, vectors):
    if {e.label for e in index.examples} != set(index.catalog):
        return None
    x = torch.stack([vectors[e.phrase] for e in index.examples])
    y = torch.eye(len(index.catalog))[[index.catalog.index(e.label) for e in index.examples]]
    return pilot.heads._linear(x, y)


def predict(index, vectors, head, phrase, method):
    if method != 'ridge':
        choice = index.recall(phrase, method, vectors)
        return asdict(choice) if choice else None
    if head is None or phrase in index.conflicts:
        return None
    w, b = head
    scores = vectors[phrase].double() @ w + b
    if not torch.isfinite(scores).all() or (scores == scores.max()).sum() != 1:
        return None
    return dict(label=index.catalog[int(scores.argmax())])


def assess(rows, choices, baseline):
    groups = {}
    for i, (row, prediction, old) in enumerate(zip(rows, choices, baseline, strict=True)):
        expected = row['selected']
        group = groups.setdefault(row['split'], dict(n=0, unordered=0, ordered=0, lost=[], fixed=[]))
        group['n'] += 1
        group['ordered'] += prediction == expected
        group['unordered'] += set(prediction) == set(expected)
        if (old == expected) != (prediction == expected):
            group['fixed' if prediction == expected else 'lost'].append(i)
    return groups


def evaluate(rows, baseline, index, vectors, method):
    head = ridge(index, vectors) if method == 'ridge' else None
    decisions = {p: predict(index, vectors, head, p, method) for p in sorted(vectors)}
    singles = []
    for group in capture.SINGLE:
        singles.append(sum(bool(decisions[p]) and decisions[p]['label'] == label
                           for p, label in zip(group, pilot.SQL, strict=True)))
    actions = []
    used = []
    for i, (r, old) in enumerate(zip(rows, baseline, strict=True)):
        phrases = capture.split(r['question'])
        # Preserve the parent's direct-label path. Never fill just one of two slots.
        choices = [decisions[p] for p in phrases]
        if (any(p in index.catalog for p in phrases) or not all(choices)
                or choices[0]['label'] == choices[1]['label']):
            actions.append(old)
        else:
            actions.append([c['label'] for c in choices])
            used.append(i)
    return dict(singles=singles, used=used, decisions=decisions, actions=actions,
                groups=assess(rows, actions, baseline))


def run(source, spoken_dir, folder, verify):
    from scripts.deepseek_local_baseline import WEIGHT_SHA

    spoken.run(source, spoken_dir, verify=True)
    feedback = spoken_dir / 'feedback'
    evidence = json.loads((feedback / 'evidence.json').read_bytes())
    ledger = json.loads((feedback / 'ledger.json').read_bytes())
    audit.replay_ledger(ledger, evidence, spoken.dataset(), list(range(8)))
    samples = observations(evidence['journal'])
    vectors = capture.load(folder, WEIGHT_SHA)
    history, old_x = pilot.load(source)
    rows = capture.pairs()
    prior = [i for i, r in enumerate(history) if r['split'] in ('sql_explicit', 'sql_natural')]
    x = torch.cat((spoken.modes.load(spoken_dir, 'controls', spoken.dataset(), WEIGHT_SHA), old_x[prior]))
    report = json.loads((feedback / 'result.json').read_bytes())
    results = {}
    for stage in ('initial', *audit.STAGES):
        ref = report['results'][stage]
        params = torch.load(feedback / (stage + '.pt'), weights_only=True, map_location='cpu')
        if audit.digest(feedback / (stage + '.pt')) != ref['weights']:
            raise ValueError('Unexpected parameter file')
        predictions, _ = pilot.score(rows, x, params)
        slots = [p['slots'] for p in predictions]
        if stage == 'initial':
            baseline = slots
        active = [] if stage == 'initial' else evidence['stages'][stage]['active']
        index = memory.ActionMemory(pilot.SQL, samples, active)
        whole = assess(rows, slots, baseline)
        if any(any(group[k] != ref['scores'][split][k] for k in ('ordered', 'unordered', 'n'))
               for split, group in whole.items()):
            raise ValueError('Different whole-request baseline')
        methods = {m: evaluate(rows, baseline, index, vectors, m)
                   for m in ('exact', 'lexical', 'cosine', 'ridge')}
        results[stage] = dict(whole=whole, methods=methods, active=active)
        if stage == 'learned':
            for method, data in methods.items():
                print(method, data['singles'], {k: g['ordered'] for k, g in data['groups'].items()},
                      'used', len(data['used']))
    if results['initial'] != results['withdrawn']:
        raise ValueError('Recall survived withdrawal')
    paths = [Path(f) for f in (__file__, capture.__file__, memory.__file__, spoken.__file__,
                               audit.__file__, capture.pooling.__file__)]
    paths.extend([feedback / 'result.json', folder / 'phrases.pt'])
    output = dict(format='spora-ui-action-memory-v1', synthetic=True, results=results,
                  inputs={p.name: audit.digest(p) for p in paths}, cases=pilot.fingerprint(rows))
    path = folder / 'result.json'
    if verify:
        if json.loads(path.read_bytes()) != json.loads(spoken.demo.canonical_payload(output)):
            raise ValueError('Action memory mismatch')
        print('Verified action memory')
    else:
        with path.open('x', encoding='utf-8') as stream:
            json.dump(output, stream, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'spoken_dir', 'folder'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.source, args.spoken_dir, args.folder, args.verify)
