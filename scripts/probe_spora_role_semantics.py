"""Frozen semantic-role probe across active, passive, and reordered clauses."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import probe_spora_role_evidence as previous
from spora import research_role_semantics as study
from spora.event_ledger import digest

prior, torch, read, save, sha = previous.prior, previous.torch, previous.read, previous.save, previous.sha
DATA = ROOT/'data/spora-role-semantics-v1.json'
SOURCE = ROOT/'runs/research/spora-role-evidence-v1-20261215'
PIN = 'a7afc1a5c54574dedaa9d964e5c17c5ccdf0e7f3d95d1ef2df221e2646c89172'


def plan():
    if sha(SOURCE/'result.json') != PIN:
        raise ValueError('Changed parent result')
    binding = prior.plan()
    files = [DATA, Path(__file__), Path(study.__file__), Path(previous.__file__)]
    return dict(parent=PIN, encoder=binding,
                files={p.name: digest(p.read_bytes().replace(b'\r\n', b'\n')) for p in files})


def inputs():
    data = read(DATA)
    if set(data) != {'train', 'dev', 'one', 'two'}:
        raise ValueError('Unexpected split names')
    rows = [r for split in data for r in study.cases(data[split], split)]
    if len(rows) != 17 * 24 or len({r['text'] for r in rows}) != len(rows):
        raise ValueError('Incomplete or repeated role material')
    if any(sum(r['label'] == k for r in rows if r['split'] == split) != 8*len(data[split])
           for split in data for k in (0, 1, 2)):
        raise ValueError('Unbalanced role labels')
    return rows


def encode(root, binding, params, examples, rows):
    prior.encode(root, binding, params, examples, [(r['split'], r['text'], r['label']) for r in rows])
    if plan()['encoder'] != binding:
        raise ValueError('Inputs changed during extraction')


def evaluate(rows, features, base):
    feature = {text: vector for text, vector in features.items()}
    train = [r for r in rows if r['split'] == 'train']
    head = study.fit(torch.stack([feature[r['text']] for r in train]),
                     [r['label'] for r in train])
    result = {}
    for split in ('train', 'dev', 'one', 'two'):
        current = [r for r in rows if r['split'] == split]
        x = torch.stack([feature[r['text']] for r in current])
        labels = [r['label'] for r in current]
        pred = (x @ head).argmax(-1).tolist()
        result[split] = dict(model=study.score(labels, pred, current),
                             first=study.score(labels, study.first_name(current), current),
                             question=study.score(labels, study.question_only(current), current),
                             pred=pred, labels=labels)
    # The existing 3-way head is only a control. It does not receive a semantic-role question.
    result['base'] = dict(parent=digest(base.numpy().tobytes()), model_dim=list(head.shape))
    return dict(result=result, weights=digest(head.numpy().tobytes()), synthetic=True, publishable=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--encode', action='store_true')
    mode.add_argument('--evaluate')
    mode.add_argument('--verify')
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = args.root
    manifest, output = root/'manifest.json', root/'result.json'
    binding = plan()
    rows = inputs()
    params, examples, _ = prior.probe.inputs()
    if args.encode:
        if root.exists():
            raise FileExistsError(root)
        encode(root, binding['encoder'], params, examples, rows)
        save(manifest, dict(plan=binding, features=sha(root/'features.json')))
        print(sha(manifest))
        return
    if args.verify and sha(output) != args.verify:
        raise ValueError('Unexpected result')
    expected = args.evaluate or read(output)['manifest']
    if (sha(manifest) != expected or read(manifest) != dict(plan=binding, features=sha(root/'features.json'))
            or sha(root/'features.pt') != read(root/'features.json')['features']):
        raise ValueError('Changed extraction')
    features = torch.load(root/'features.pt', map_location='cpu', weights_only=True)
    if list(features) != [r['text'] for r in rows]:
        raise ValueError('Changed feature order')
    result = evaluate(rows, features, params[0])
    result['manifest'] = expected
    if args.verify:
        if read(output) != result:
            raise ValueError('Replay drift')
    else:
        save(output, result)
    print(sha(output), result['weights'])
    for split, values in result['result'].items():
        if split in ('train', 'dev', 'one', 'two'):
            print(split, {k: v for k, v in values.items() if isinstance(v, dict)})


if __name__ == '__main__':
    main()
