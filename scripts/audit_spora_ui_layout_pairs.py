"""Compare direction-only readouts while keeping text decisions and action scores fixed."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from scripts import capture_spora_ui_layout_pairs as capture


pilot = capture.pilot


def fit(rows, features, method):
    if (not rows or len(rows) % 2 or features.ndim != 3 or features.shape[:2] != (len(rows), 5)
            or not torch.isfinite(features).all() or any(r['split'] != 'practice' for r in rows)):
        raise ValueError('Invalid practice set')
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if ((a['layout'], b['layout']) != ('row', 'col') or a['selected'] != b['selected']
                or a['labels'] != b['labels'] or a['question'] == b['question']):
            raise ValueError('Invalid layout pair')
    x = features[:, 0].double()
    midpoint = x.mean(0)
    delta = (x[::2] - x[1::2]) / 2
    if method == 'mean':
        w = delta.mean(0)
    elif method == 'paired':
        targets = torch.cat((torch.ones(len(delta)), -torch.ones(len(delta))))
        w, _ = pilot.heads._linear(torch.cat((delta, -delta)), targets)
    elif method == 'ridge':
        w, _ = pilot.heads._linear(x, torch.tensor([1., -1.] * len(delta)))
    else:
        raise ValueError('Unknown direction method')
    if not torch.isfinite(w).all() or not w.any():
        raise ValueError('Invalid projection')
    return dict(weight=w, bias=-(midpoint @ w))


def apply_direction(choice, features, head):
    if choice['layout'] not in ('row', 'col'):
        return choice
    score = features[0].double() @ head['weight'] + head['bias']
    if not torch.isfinite(score):
        raise ValueError('Non-finite direction')
    layout = 'row' if score > 0 else 'col' if score < 0 else None
    return dict(choice, direction_score=float(score), layout=layout,
                selected=choice['selected'] if layout else None)


def summarize(rows, predictions, baseline):
    result = {}
    for i, (r, p, b) in enumerate(zip(rows, predictions, baseline, strict=True)):
        if (b['layout'] == 'text') != (p['layout'] == 'text') or p['slots'] != b['slots']:
            raise ValueError('Changed mode or controls')
        group = result.setdefault(r['split'], dict(n=0, exact=0, layout=0, fixed=[], lost=[]))
        group['n'] += 1
        group['exact'] += pilot.match(r, p)
        group['layout'] += r['layout'] == p['layout']
        if pilot.match(r, p) != pilot.match(r, b):
            group['fixed' if pilot.match(r, p) else 'lost'].append(i)
    return result


def pairs(rows, predictions):
    groups = {}
    for i in range(0, len(rows), 4):
        batch = rows[i:i+4]
        if len(batch) != 4 or [r['layout'] for r in batch] != ['row', 'col', 'row', 'col']:
            raise ValueError('Expected direction and order reversal')
        first = batch[0]
        if any(r['split'] != first['split'] or r['labels'] != first['labels']
               or r['selected'] != (first['selected'] if j < 2 else first['selected'][::-1])
               for j, r in enumerate(batch)):
            raise ValueError('Broken reversal group')
        counts = groups.setdefault(first['split'], dict(n=0, direction=0, both=0, order=0, all_four=0))
        exact = [pilot.match(r, p) for r, p in zip(batch, predictions[i:i+4], strict=True)]
        layout = [r['layout'] == predictions[i+j]['layout'] for j, r in enumerate(batch)]
        counts['n'] += 2
        counts['all_four'] += all(exact)
        for a, b in ((0, 1), (2, 3)):
            counts['direction'] += layout[a] and layout[b]
            counts['both'] += exact[a] and exact[b]
        for a, b in ((0, 2), (1, 3)):
            counts['order'] += exact[a] and exact[b]
    return groups


def evaluate(source, folder):
    torch.set_num_threads(1)
    history, old_x = pilot.load(source)
    rows, x = capture.load(folder / 'layout.pt')
    practice = [i for i, r in enumerate(rows) if r['split'] == 'practice']
    held = [i for i, r in enumerate(rows) if r['split'] in ('explicit', 'natural')]
    parent = pilot.train(history, old_x, [])
    old, _ = pilot.score(history, old_x, parent)
    base, _ = pilot.score(rows, x, parent)
    results, params = {}, {}
    for method in ('parent', 'mean', 'paired', 'ridge'):
        prev, now = old, base
        if method != 'parent':
            head = fit([rows[i] for i in practice], x[practice], method)
            params[method] = head
            prev = [apply_direction(p, v, head) for p, v in zip(old, old_x, strict=True)]
            now = [apply_direction(p, v, head) for p, v in zip(base, x, strict=True)]
        results[method] = dict(history=summarize(history, prev, old), fresh=summarize(rows, now, base),
                               pairs=pairs([rows[i] for i in held], [now[i] for i in held]),
                               predictions=pilot.fingerprint([prev, now]))
    return results, params


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(source, folder, out, verify):
    from scripts.deepseek_local_baseline import MODEL, sha, WEIGHT_SHA

    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Unexpected backbone')
    results, params = evaluate(source, folder)
    files = [source / 'capture.pt', folder / 'layout.pt', Path(__file__),
             Path(capture.__file__), Path(pilot.__file__), Path(pilot.heads.__file__)]
    report = dict(format='spora-ui-layout-pairs-v1', synthetic=True, results=results,
                  inputs={p.name: digest(p) for p in files})
    path = out / 'result.json'
    weights = out / 'heads.pt'
    if verify:
        saved = torch.load(weights, weights_only=True, map_location='cpu')
        if (json.loads(path.read_bytes()) != report or saved.keys() != params.keys()
                or any(saved[m].keys() != head.keys() or any(
                    saved[m][k].dtype != v.dtype or not torch.equal(saved[m][k], v)
                    for k, v in head.items()) for m, head in params.items())):
            raise ValueError('Layout replay mismatch')
        print('Verified layout replay')
    else:
        out.mkdir(parents=True, exist_ok=False)
        torch.save(params, weights)
        path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    for method, result in results.items():
        print(method, result['pairs'], {k: v['exact'] for k, v in result['fresh'].items()},
              {k: v['exact'] for k, v in result['history'].items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.source, args.folder, args.out, args.verify)
