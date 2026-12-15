"""Move the modality instruction without changing the requested actions."""

import argparse
import json
from pathlib import Path

import torch

from scripts import audit_spora_ui_modalities as audit


capture = audit.capture
digest = audit.pooling.audit.digest


def reverse(row):
    stem, boundary, ending = row['question'].partition('。')
    if not boundary or ending not in set(sum(capture.TEST_SUFFIX, ())):
        raise ValueError('Expected a held-out instruction')
    return dict(row, question=ending + stem + boundary)


def run(folder, out, verify):
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha

    torch.set_num_threads(1)
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Unexpected backbone')
    rows = capture.dataset()
    held = [r for r in rows if r['split'] != 'train']
    changed = [reverse(r) for r in held]
    saved = folder / 'pilot'
    report = json.loads((saved / 'result.json').read_bytes())
    for path in (Path(capture.__file__), Path(audit.__file__), folder / 'requests.pt'):
        if digest(path) != report['inputs'][path.name]:
            raise ValueError('Stale pilot')
    path = out / 'front.pt'
    if not verify:
        out.mkdir(parents=True, exist_ok=False)
        vectors = audit.pooling.extract(changed)['weighted']
        torch.save(dict(features=vectors, cases=audit.pilot.fingerprint(changed)), path)
    data = torch.load(path, weights_only=True, map_location='cpu')
    vectors = data['features']
    if (data['cases'] != audit.pilot.fingerprint(changed) or vectors.shape != (len(held), 1536)
            or not torch.isfinite(vectors).all()):
        raise ValueError('Position feature mismatch')
    features = audit.load(folder, 'requests', rows, WEIGHT_SHA)['weighted']
    train = [i for i, r in enumerate(rows) if r['split'] == 'train']
    test = [i for i, r in enumerate(rows) if r['split'] != 'train']
    w, b = audit.train([rows[i] for i in train], features[train], 'joint')
    head = torch.load(saved / 'heads.pt', weights_only=True, map_location='cpu')['weighted_joint']
    if not torch.equal(head['weight'], w) or not torch.equal(head['bias'], b):
        raise ValueError('Different modality parameters')
    original = report['results']['weighted_joint']['predictions']
    before = [audit.decode(s) for s in features[test].double() @ w + b]
    after = [audit.decode(s) for s in vectors.double() @ w + b]
    if before != [p['mode'] for p in original]:
        raise ValueError('Different initial decisions')
    results = {}
    for split in ('explicit', 'natural'):
        indices = [i for i, r in enumerate(held) if r['split'] == split]
        controls = [i for i in indices if held[i]['mode'] != 'text']
        good = lambda i, modes: held[i]['mode'] == modes[i]
        results[split] = dict(
            before=sum(good(i, before) for i in indices), after=sum(good(i, after) for i in indices),
            stable=sum(good(i, before) and good(i, after) for i in indices),
            changed=sum(before[i] != after[i] for i in indices),
            old_layout=sum(held[i]['layout'] == original[i]['layout'] for i in controls),
            old_order=sum(held[i]['selected'] == original[i]['selected'] for i in controls),
        )
    output = dict(format='spora-ui-modality-position-v1', results=results, synthetic=True,
                  decisions=after, source=digest(saved / 'result.json'), features=digest(path),
                  script=digest(Path(__file__)))
    result = out / 'result.json'
    if verify:
        if json.loads(result.read_bytes()) != output:
            raise ValueError('Position replay mismatch')
    else:
        result.write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.folder, args.out, args.verify)
