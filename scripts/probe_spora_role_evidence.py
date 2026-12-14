"""Matched-word evidence vs person attribution. Isolated synthetic examples only."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_role_abstention as audit
from spora import research_role_evidence as study
from spora.event_ledger import digest

layers, torch, sha, read = audit.layers, audit.torch, audit.sha, audit.read
prior = layers.prior
save = layers.save
DATA = ROOT/'data/spora-role-evidence-v1.json'
AUDIT = 'b5b3376d077a32498d0f97189cab78f5eed3926a1030926ea1dcd3bdcd075de7'


def plan():
    if sha(audit.SOURCE/'abstention.json') != AUDIT or sha(audit.SOURCE/'result.json') != audit.PIN:
        raise ValueError('History changed')
    files = (DATA, Path(__file__), Path(audit.__file__), Path(study.__file__),
             ROOT/'spora/research_relation_chain.py', ROOT/'spora/research_ttt_ntp.py')
    return dict(source=audit.PIN, audit=AUDIT, prior=layers.plan(),
                files={p.name: digest(p.read_bytes().replace(b'\r\n', b'\n')) for p in files})


def cases(used):
    data = read(DATA)
    rows = []
    for name in ('train', 'spare', 'shared'):
        if len(data[name]) != 4:
            raise ValueError('Expected four frames per group')
        for text, y in study.contrasts(data[name]):
            if text in used:
                raise ValueError('Duplicate input: '+text)
            used.add(text)
            rows.append((name, text, y))
    return rows


def evaluate(old, bank, parent, rows, new):
    groups = {g: old[g] for g in ('history', 'one', 'two', 'anchors', 'seen')}
    for g in ('train', 'spare', 'shared'):
        groups[g] = [(s, y) for name, s, y in rows if name == g]
    features = {s: x[layers.CONTROL] for s, x in bank.items()}
    features.update(new)
    anchors, anchor_labels = audit.batch(features, groups['anchors'])
    train, labels = audit.batch(features, groups['train'])
    test, _ = audit.batch(features, sum(groups.values(), []))
    arms, drift = study.compare(parent, anchors, anchor_labels, train, labels, test)
    offset, report = 0, {}
    historical = read(audit.SOURCE/'result.json')['report']
    for name, items in groups.items():
        y = [label for _, label in items]
        pred = {k: p[offset:offset+len(y)].tolist() for k, p in arms.items()}
        offset += len(y)
        if name in historical and pred['parent'] != historical[name]['parent']['pred']:
            raise ValueError('Frozen predictions changed: '+name)
        report[name] = {}
        for k, values in pred.items():
            metrics = prior.metrics(y, values, pred['parent'])
            if name in ('train', 'spare', 'shared'):
                metrics.update(study.paired(y, values))
            report[name][k] = dict(pred=values, metrics=metrics)

    # Retire whole source frames, always rebuilding from the remaining active examples.
    steps = []
    for count in (0, 1, 2, 3, 4, 3, 2, 1, 0):
        end = 18*count
        model = study.ProtectedRoles(parent, anchors, train[:end], labels[:end])
        state = {}
        for k, pred in zip(('protected', 'divided'), model.predict(test), strict=True):
            if count == 0 and not torch.equal(pred, arms['parent']):
                raise ValueError('Incomplete rollback')
            if count == 4 and not torch.equal(pred, arms[k]):
                raise ValueError('Changed full prediction')
            anchor_start = sum(len(groups[g]) for g in ('history', 'one', 'two'))
            region = slice(anchor_start, anchor_start+len(anchors))
            if not torch.equal(pred[region], arms['parent'][region]):
                raise ValueError('Changed protected decision')
            state[k] = dict(pred=digest(pred.numpy().tobytes()),
                            losses=int(((pred[:anchor_start] != arms['parent'][:anchor_start]) &
                                        (arms['parent'][:anchor_start] == torch.tensor(
                                            [v for g in ('history', 'one', 'two') for _, v in groups[g]]))).sum()))
        state['weights'] = [digest(t.numpy().tobytes()) for b in model.banks if b is not None
                            for t in (b.keys, b.values)]
        steps.append(state)
    if steps != steps[::-1]:
        raise ValueError('Withdrawal differed from effective-set fit')
    return dict(synthetic=True, publishable=False, report=report, steps=steps, drift=drift)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--encode', action='store_true')
    mode.add_argument('--evaluate')
    mode.add_argument('--verify')
    args = parser.parse_args()
    root = args.root
    torch.set_num_threads(2)
    binding = plan()
    groups, bank, parent, _, _ = audit.restore()
    rows = cases(set(bank))
    manifest, output = root/'manifest.json', root/'result.json'
    if args.encode:
        if root.exists():
            raise FileExistsError(root)
        params, examples, _ = prior.probe.inputs()
        prior.encode(root, prior.plan(), params, examples, rows)
        if plan() != binding:
            raise ValueError('Changed inputs')
        save(manifest, dict(plan=binding, features=sha(root/'features.json')))
        print(sha(manifest))
        return
    if args.verify and sha(output) != args.verify:
        raise ValueError('Unexpected report')
    expected = args.evaluate or read(output)['manifest']
    if (sha(manifest) != expected or read(manifest) != dict(plan=binding, features=sha(root/'features.json'))
            or sha(root/'features.pt') != read(root/'features.json')['features']):
        raise ValueError('Different extraction')
    new = torch.load(root/'features.pt', map_location='cpu', weights_only=True)
    if list(new) != [text for _, text, _ in rows]:
        raise ValueError('Different inputs')
    result = evaluate(groups, bank, parent, rows, new)
    result['manifest'] = expected
    if args.verify:
        if read(output) != result:
            raise ValueError('Replay drift')
    else:
        save(output, result)
    print(sha(output), 'drift', result['drift'])
    for group, scores in result['report'].items():
        print(group, {k: v['metrics']['correct'] for k, v in scores.items()})


if __name__ == '__main__':
    main()
