"""Post-hoc paired interventions on a frozen historical role router, without updating it."""
import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import probe_spora_role_routing as run

SOURCE = ROOT/'runs/research/spora-role-routing-v1-20261215'
PIN = '6659947c2765bd6edde2d47f4dbdb0d5e878886e98633889e6cfb42d07b066e3'
torch = run.torch


def swap(parent_a, delta_a, parent_b, delta_b):
    # Compare both orders, since an argmax can change only after two simultaneous interventions.
    return [int((p+d).argmax()) for p, d in ((parent_a, delta_a), (parent_b, delta_a),
                                             (parent_a, delta_b), (parent_b, delta_b))]


def audit():
    if run.sha(SOURCE/'result.json') != PIN:
        raise ValueError('Unexpected experiment')
    saved = run.read(SOURCE/'result.json')
    if (run.sha(SOURCE/'extraction.json') != saved['extraction'] or
            run.read(SOURCE/'extraction.json') != dict(plan=run.plan(), features=run.sha(SOURCE/'features.json'))
            or run.sha(SOURCE/'features.pt') != run.read(SOURCE/'features.json')['features']):
        raise ValueError('Changed historical inputs')
    params, examples, _ = run.prior.probe.inputs()
    manifest = run.read(run.prior.prior.SOURCE/'result.json')['manifest']
    public = run.prior.review.audit.Ed25519PublicKey.from_public_bytes(bytes.fromhex(manifest['public']))
    service = run.prior.review.Review(run.prior.prior.SOURCE/'full/isolated.jsonl', run.prior.review.audit.tokenizer(), public)
    state = service._read(run.prior.review.Heads(**manifest['snapshots']['full']))
    model = run.prior.separate.IndependentRoles(*params)
    model.refresh(run.prior.roles.support(state))
    if run.prior.signature(model) != run.read(run.SOURCE/'result.json')['steps'][12]['units']:
        raise ValueError('Changed historical parameters')
    router = run.routing.RoleRouting(model)
    ids = {row[1]: n for n, row in enumerate(examples)}
    features = torch.load(SOURCE/'features.pt', map_location='cpu', weights_only=True)
    results = saved['steps'][12]['results']
    parts, comparisons = {}, []
    for group, text, label in run.cases(params):
        x = features[text]
        parent = x @ model.base
        selected = router.read(x)[1]['local'][2]
        idx = len(parts.setdefault(group, []))
        if selected is None or ids[selected] != results[group]['local']['selected'][idx]:
            raise ValueError('Expected same recorded nonempty choice')
        delta = model.units[selected][1].read(x)
        if (int(parent.argmax()) != results[group]['parent'][idx] or
                int((parent+delta).argmax()) != results[group]['local']['pred'][idx]):
            raise ValueError('Score reconstruction drift')
        parts[group].append((parent, delta, selected, label))
    for group in run.GROUPS:
        for i, (a, b) in enumerate(zip(*(parts[group+t] for t in run.TOPICS), strict=True)):
            if a[2:] != b[2:]:
                raise ValueError('Must hold selected unit and ground truth constant')
            aa, ba, ab, bb = swap(*a[:2], *b[:2])
            comparisons.append(dict(group=group, index=i, label=a[3], unit=ids[a[2]], original=[aa, bb],
                                    change_parent=ba, change_delta=ab, parent=[int(a[0].argmax()), int(b[0].argmax())]))
    # Measure the coverage of the reference bank separately from the held-out distribution.
    # Evaluation vectors only describe the fitted router; they never calibrate a prediction.
    queries = torch.stack(list(features.values())).double()
    keys = model.keys.double()
    measures = dict(reference_top10=router.radii[1], reference_mean=(keys @ model.anchors.double().T).mean(1),
                    query_top10=run.routing.density(keys, queries), query_mean=(keys @ queries.T).mean(1))
    popularity = [dict(unit=ids[frame], **{k: dict(score=float(v[i]), rank=1+int((v > v[i]).sum()))
                                          for k, v in measures.items()}) for i, frame in enumerate(router.frames)]
    return dict(source=PIN, script=run.digest(Path(__file__).read_bytes().replace(b'\r\n', b'\n')),
                comparisons=comparisons, popularity=popularity, synthetic=True, publishable=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--verify', metavar='SHA256')
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = audit()
    if args.verify:
        if run.sha(args.output) != args.verify or run.read(args.output) != report:
            raise ValueError('Changed paired diagnosis')
    else:
        run.save(args.output, report)
    changed = [r for r in report['comparisons'] if r['original'][0] != r['original'][1]]
    for side in (0, 1):
        print('toward', side, Counter((r['change_parent' if side else 'change_delta'] == r['original'][side],
                                     r['change_delta' if side else 'change_parent'] == r['original'][side])
                                    for r in changed))
    print(run.sha(args.output), 'changed pairs', len(changed),
          max(report['popularity'], key=lambda r: r['query_mean']['score']))
