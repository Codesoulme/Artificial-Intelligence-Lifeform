"""Paired score and representation diagnostics only. No thresholds or labels fitted."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import probe_spora_role_subspace as probe

PIN = '95c2783c8607b71a5006ea522e99b4be11c11eddd1ba80d4eeb1e3e8b2f66b3d'
torch, read, sha = probe.torch, probe.read, probe.sha


def energy(x):
    roles = x[:, :, 0] - x[:, :, 1]
    topics = x[::2] - x[1::2]
    return dict(role=float(roles.square().sum(-1).mean()),
                familiar=float(topics[0].square().sum(-1).mean()),
                unseen=float(topics[1].square().sum(-1).mean()))


def diagnostics(scores):
    margins = scores[:, :, :, 0] - scores[:, :, :, 1]
    contrast = margins[:, :, 0] - margins[:, :, 1]
    uncertainty = scores[:, :, :, 2] - scores[:, :, :, :2].amax(-1)
    unknown = uncertainty[:, :, 2] - uncertainty[:, :, :2].amax(-1)
    return dict(ordered=int((contrast > 0).sum()), tied=int((contrast == 0).sum()),
                four_topics=int((contrast > 0).all(0).sum()), unknown_ordered=int((unknown > 0).sum()),
                contrasts=contrast.tolist(), unknown=unknown.tolist())


def audit(root):
    if sha(root/'result.json') != PIN:
        raise ValueError('Unrecognized score experiment')
    saved = read(root/'result.json')
    if (sha(root/'extraction.json') != saved['extraction'] or
            read(root/'extraction.json') != dict(plan=probe.plan(), features=sha(root/'features.json'))
            or sha(root/'features.pt') != read(root/'features.json')['features']):
        raise ValueError('Changed protocol or inputs')
    params, examples, _ = probe.prior.probe.inputs()
    rows = list(probe.cases(params))
    words = torch.load(root/'features.pt', map_location='cpu', weights_only=True)
    pairs = torch.stack([words[t] for g, t, _ in rows if g == 'cal']).reshape(12, 4, -1)
    x = torch.stack([words[t] for g, t, _ in rows if g != 'cal']).reshape(4, 8, 3, -1)
    space = probe.study.TopicSpace(pairs)
    sham = probe.study.TopicSpace(pairs, shuffle=True)
    model = probe.prior.separate.IndependentRoles(*params)
    support = dict(probe.prior.history(probe.prior.review.audit.tokenizer()))['add12']
    model.refresh(support)
    if probe.prior.signature(model) != read(probe.run.SOURCE/'result.json')['steps'][12]['units']:
        raise ValueError('Unexpected parameter set')
    results = saved['steps'][12]['results']
    report = {}
    for arm in ('parent', *probe.ARMS):
        scores = []
        for topic, batch in zip(probe.TEST, x, strict=True):
            reference = results[topic]
            for i, vector in enumerate(batch.flatten(0, 1)):
                value = vector @ model.base
                expected = reference['parent'][i]
                if arm != 'parent':
                    expected = reference[arm]['pred'][i]
                    choice = reference[arm]['selected'][i]
                    if choice is not None:
                        bank = model.units[examples[choice][1]][1]
                        transform = sham if arm == 'sham' else space
                        v = transform.remove(vector).float() if arm in ('residual', 'both', 'sham') else vector
                        value = value + bank.read(v)
                if int(value.argmax()) != expected:
                    raise ValueError('Different decision from stored route')
                scores.append(value.double())
        report[arm] = diagnostics(torch.stack(scores).reshape(4, 8, 3, 3))
    return dict(source=PIN, script=probe.digest(Path(__file__).read_bytes().replace(b'\r\n', b'\n')),
                raw=energy(x.double()), projected=energy(space.remove(x)), shuffled=energy(sham.remove(x)),
                scores=report, synthetic=True, publishable=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--verify', metavar='SHA256')
    args = parser.parse_args()
    torch.set_num_threads(2)
    path = args.root/'contrasts.json'
    data = audit(args.root)
    if args.verify:
        if sha(path) != args.verify or read(path) != data:
            raise ValueError('Contrast replay drift')
    else:
        probe.save(path, data)
    print(sha(path), data['raw'], data['projected'], data['shuffled'])
    for arm, scores in data['scores'].items():
        print(arm, {k: v for k, v in scores.items() if isinstance(v, int)})
