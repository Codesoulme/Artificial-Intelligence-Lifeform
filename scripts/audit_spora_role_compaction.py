"""Measure protected-score leakage separately from out-of-sample regression."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import probe_spora_role_evidence as probe
from spora import research_role_compaction as compact

PIN = 'a7afc1a5c54574dedaa9d964e5c17c5ccdf0e7f3d95d1ef2df221e2646c89172'
sha, read, torch, digest = probe.sha, probe.read, probe.torch, probe.digest


def evaluate(root):
    if sha(root/'result.json') != PIN:
        raise ValueError('Unexpected source')
    saved = read(root/'result.json')
    if (sha(root/'manifest.json') != saved['manifest'] or
            read(root/'manifest.json') != dict(plan=probe.plan(), features=sha(root/'features.json'))
            or sha(root/'features.pt') != read(root/'features.json')['features']):
        raise ValueError('Changed feature bank')
    groups, bank, base, _, _ = probe.audit.restore()
    rows = probe.cases(set(bank))
    features = {s: v[probe.layers.CONTROL] for s, v in bank.items()}
    features.update(torch.load(root/'features.pt', weights_only=True, map_location='cpu'))
    for g in ('train', 'spare', 'shared'):
        groups[g] = [(s, y) for name, s, y in rows if name == g]
    anchors, _ = probe.audit.batch(features, groups['anchors'])
    train, y = probe.audit.batch(features, groups['train'])
    x, _ = probe.audit.batch(features, [row for g in saved['report'] for row in groups[g]])
    ref = torch.cat((anchors @ base, probe.study._separate(anchors @ base)), 1)
    steps = []
    for i, count in enumerate((0, 1, 2, 3, 4, 3, 2, 1, 0)):
        n = 18*count
        model = probe.study.ProtectedRoles(base, anchors, train[:n], y[:n])
        params = [t for b in model.banks if b is not None for t in (b.keys, b.values)]
        previous = saved['steps'][i]
        if [digest(t.numpy().tobytes()) for t in params] != previous['weights']:
            raise ValueError('Changed weights')
        orig = model.predict(x)
        for key, pred in zip(('protected', 'divided'), orig, strict=True):
            if digest(pred.numpy().tobytes()) != previous[key]['pred']:
                raise ValueError('Changed predictions')
        state = dict(count=n, source_bytes=sum(t.numel()*t.element_size() for t in params),
                     original_drift=float((torch.cat(model.scores(anchors), 1)-ref).abs().max()))
        for key, project in [('double', False), ('projected', True)]:
            delta = compact.compile_delta(model, anchors, project=project)
            corrected = compact.scores(anchors, base, delta)
            pred = compact.predictions(compact.scores(x, base, delta))
            changed = [int((p != q).sum()) for p, q in zip(pred, orig, strict=True)]
            if project and not torch.equal(corrected, ref):
                raise ValueError('Protected scores changed')
            if count == 0 and any(changed):
                raise ValueError('Incomplete removal')
            state[key] = dict(drift=float((corrected-ref).abs().max()), changes=changed,
                              bytes=delta.numel()*delta.element_size(), weights=digest(delta.numpy().tobytes()))
        steps.append(state)
    if steps != steps[::-1] or steps[4]['original_drift'] != saved['drift']:
        raise ValueError('Inconsistent replay')
    return dict(source=PIN, synthetic=True, publishable=False, steps=steps, rows=len(x),
                files={p.name: digest(p.read_bytes().replace(b'\r\n', b'\n'))
                       for p in (Path(__file__), Path(compact.__file__))})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--verify')
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = evaluate(args.root)
    path = args.root/'compaction.json'
    if args.verify:
        if sha(path) != args.verify or read(path) != report:
            raise ValueError('Compaction replay drift')
    else:
        probe.save(path, report)
    print(sha(path), report['rows'])
    for step in report['steps'][:5]:
        print(step['count'], step['source_bytes'], step['original_drift'],
              [(step[k]['drift'], step[k]['changes']) for k in ('double', 'projected')])
