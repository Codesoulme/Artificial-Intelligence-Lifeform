"""Paired comma intervention using the sealed date-role classifiers."""
import argparse
from pathlib import Path

from scripts import probe_spora_cutoff_spans as trial

encoder, torch, sha, save, read = trial.encoder, trial.torch, trial.sha, trial.save, trial.read
DATA = encoder.ROOT/'data/spora-cutoff-boundaries-v1.json'
SOURCE = encoder.ROOT/'runs/research/spora-cutoff-spans-v1-20261216'
PIN = '19a030308735e70fb30fafb437205ae53358890f558351b25462e0382711e68a'


def inputs():
    rows = trial.inputs()
    frames = read(DATA)
    if len(frames) != 8:
        raise ValueError('Expected eight contrasts')
    for group, sep in [('joined', ''), ('split', '，')]:
        for cutoff, fact, first, second in frames:
            for label, (x, y) in enumerate(((cutoff, fact), (fact, cutoff), (first, second))):
                if any(s.count('{d}') != 1 or '，' in s for s in (x, y)):
                    raise ValueError('Invalid fragment')
                text = x.format(d='{a}') + sep + y.format(d='{b}') + '。'
                rows.append((group, text.format(a='甲日', b='乙日'), label, text))
    if len({r[1] for r in rows}) != len(rows):
        raise ValueError('Repeated question')
    return rows


def plan():
    if sha(SOURCE/'result.json') != PIN:
        raise ValueError('Changed parent')
    parent = read(SOURCE/'result.json')
    if (sha(SOURCE/'plan.json') != parent['plan'] or trial.plan() != read(SOURCE/'plan.json') or
            sha(SOURCE/'features.pt') != parent['manifest']['features']):
        raise ValueError('Changed dependency')
    return dict(parent=PIN, script=sha(Path(__file__)), data=sha(DATA), synthetic=True,
                decision='Diagnostic only. Compare fixed heads on eight paired triples with and without comma.')


def paired(a, b):
    before, after = a['choices'], b['choices']
    if len(before) != 24 or len(after) != 24:
        raise ValueError('Expected eight pairs of triples')
    delta = [(x == i%3, y == i%3) for i, (x, y) in enumerate(zip(before, after, strict=True))]
    result = dict(gained=delta.count((False, True)), lost=delta.count((True, False)),
                  both=delta.count((True, True)), neither=delta.count((False, False)),
                  stable_groups=sum(all(x and y for x, y in delta[i:i+3]) for i in range(0, 24, 3)))
    if 'roles' in a:
        result['strict_groups'] = sum(tuple(map(tuple, a['roles'][i:i+3])) == trial.PAIRS ==
                                      tuple(map(tuple, b['roles'][i:i+3])) for i in range(0, 24, 3))
    return result


def evaluate(rows, bank):
    results = trial.evaluate(rows, bank)
    parent = read(SOURCE/'result.json')['results']
    summary = {}
    for name, arm in results.items():
        stages = {'fixed': dict(metrics=arm)} if name == 'rule' else arm
        for stage, model in stages.items():
            metrics = model['metrics']
            a, b = metrics.pop('joined'), metrics.pop('split')
            if stage in ('fixed', 'updated'):
                summary[name] = dict(joined=a, split=b, delta=paired(a, b))
    if results != parent:
        raise ValueError('Historical prediction or coefficient changed')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--run')
    mode.add_argument('--verify')
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows, binding = inputs(), plan()
    old = torch.load(SOURCE/'features.pt', weights_only=True, map_location='cpu')
    prompts = trial.prompts(rows)
    new = [s for s in prompts if s not in old]
    root = args.root
    spec, path, output = root/'plan.json', root/'features.pt', root/'result.json'
    if args.prepare:
        root.mkdir(exist_ok=False)
        save(spec, binding)
        print('Plan', sha(spec), 'new', len(new))
        return
    if read(spec) != binding:
        raise ValueError('Changed plan')
    if args.run:
        if args.run != sha(spec) or path.exists() or output.exists():
            raise ValueError('Fresh matching plan required')
        controls = {s: old[s] for s in list(old)[:12]}
        texts = list(controls) + new
        vectors = encoder.encode(dict(cases=[(s, None) for s in texts]), controls)
        if plan() != binding or sha(encoder.loader.MODEL/'model.safetensors') != encoder.loader.WEIGHT_SHA:
            raise ValueError('Changed inputs')
        with path.open('xb') as stream:
            torch.save({s: v.clone() for s, v in zip(new, vectors[12:, encoder.CONTROL], strict=True)}, stream)
        manifest = dict(features=sha(path), new=len(new), peak=torch.cuda.max_memory_allocated())
    else:
        if sha(output) != args.verify:
            raise ValueError('Changed result')
        manifest = read(output)['manifest']
        if sha(path) != manifest['features']:
            raise ValueError('Changed features')
    extra = torch.load(path, map_location='cpu', weights_only=True)
    if list(extra) != new:
        raise ValueError('Mismatched prompts')
    result = dict(plan=sha(spec), manifest=manifest, results=evaluate(rows, old | extra))
    if args.verify:
        if result != read(output):
            raise ValueError('Replay drift')
        print('Verified')
    else:
        save(output, result)
    print('Result', sha(output), manifest)
    for name, arm in result['results'].items():
        print(name, arm['joined']['correct'], arm['split']['correct'], arm['delta'])


if __name__ == '__main__':
    main()
