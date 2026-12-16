"""Paired, unseen retrieval queries with and without an explicit clause boundary."""
import argparse
from pathlib import Path

from scripts import probe_spora_temporal_factorization as trial

torch, sha, read, save = trial.torch, trial.sha, trial.read, trial.save
encoder = trial.spans.encoder
SOURCE = encoder.ROOT/'runs/research/spora-temporal-factorization-v9-20261216'
PIN = 'd17430b33fcafc1dcd359661ece1e69fd91fb52a2adc10d89d4b330cb2836ee8'
DATA = encoder.ROOT/'data/spora-temporal-contrasts-v1.json'
GROUPS = ('plain', 'comma')


def inputs():
    frames = read(DATA)
    if len(frames) != 8:
        raise ValueError('Expected eight scenarios')
    rows = []
    for group, sep in zip(GROUPS, ('', '，'), strict=True):
        for cutoff, fact, second, version, compare in frames:
            if any(s.count('{d}') != 1 or '，' in s for s in (cutoff, fact, second, version, compare)):
                raise ValueError('Invalid date fragment')
            pairs = [(cutoff, fact), (fact, cutoff), (fact, second), (version, compare)]
            for j, (a, b) in enumerate(pairs):
                pattern = a.format(d='{a}') + sep + b.format(d='{b}') + '。'
                rows.append((group, pattern.format(a='甲日', b='乙日'), trial.ROLES[j], trial.INTENTS[j], pattern, j))
    if len(set(r[1] for r in rows)) != len(rows):
        raise ValueError('Repeated contrast')
    return rows


def plan():
    if (sha(SOURCE/'result.json') != PIN or sha(SOURCE/'plan.json') != read(SOURCE/'result.json')['plan']
            or read(SOURCE/'plan.json') != trial.plan()):
        raise ValueError('Changed parent experiment')
    return dict(parent=PIN, script=sha(Path(__file__)), data=sha(DATA), synthetic=True,
                decision='Primary: both centered, updated. Require all four requests correct in both forms '
                         'for all eight scenarios and no historical losses before considering generation. '
                         'Report role-only routing as a restricted four-pattern control, not an open-world policy.')


def paired(a, b):
    if len(a) != 32 or len(b) != 32:
        raise ValueError('Incomplete contrast set')
    pairs = list(zip(a, b, strict=True))
    return dict(both=pairs.count((True, True)), gained=pairs.count((False, True)),
                lost=pairs.count((True, False)), neither=pairs.count((False, False)),
                groups=sum(all(x and y for x, y in pairs[i:i+4]) for i in range(0, 32, 4)))


def score(prior, fresh, bank):
    arms = trial.evaluate(prior + fresh, bank)
    previous = read(SOURCE/'result.json')['results']
    report = {}
    for name, stages in arms.items():
        report[name] = {}
        for stage, state in stages.items():
            part = {g: state['metrics'].pop(g) for g in GROUPS}
            if state != previous[name][stage]:
                raise ValueError('Changed coefficients, predictions or historical evidence')
            roles = [pair for g in GROUPS for pair in part[g]['roles']]
            implied = [trial.INTENTS[trial.ROLES.index(tuple(p))] for p in roles]
            control = trial.metric(fresh, roles, implied)
            report[name][stage] = {key: dict(**m, paired=paired(*(m[g]['final'] for g in GROUPS)))
                                   for key, m in [('joint', part), ('roles_only', control)]}
    return report


def extract(texts, old, path, binding):
    controls = {s: old[s] for s in list(old)[:12]}
    if len(controls) != 12 or old.keys() & set(texts):
        raise ValueError('Invalid reference partition')
    queries = list(controls) + texts
    features = encoder.encode(dict(cases=[(s, None) for s in queries]), controls)
    vectors = features[:, encoder.CONTROL]
    if not torch.equal(vectors[:12], torch.stack(list(controls.values()))):
        raise ValueError('Historical vectors changed')
    if plan() != binding or sha(encoder.loader.MODEL/'model.safetensors') != encoder.loader.WEIGHT_SHA:
        raise ValueError('Changed sources')
    with path.open('xb') as stream:
        torch.save({s: v.clone() for s, v in zip(texts, vectors[12:], strict=True)}, stream)
    return dict(features=sha(path), controls=len(controls), new=len(texts), peak=torch.cuda.max_memory_allocated())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--encode')
    mode.add_argument('--evaluate')
    mode.add_argument('--verify')
    args = cli.parse_args()
    torch.set_num_threads(6)
    prior, fresh = trial.inputs() + trial.regressions(), inputs()
    binding = plan()
    old = trial.load_bank(prior)
    if any(row[1] in old for row in fresh):
        raise ValueError('Repeated complete question')
    texts = [s for s in trial.prompts(fresh) if s not in old]
    root = args.root
    spec, path, manifest, output = (root/p for p in ('plan.json', 'features.pt', 'manifest.json', 'result.json'))
    if args.prepare:
        root.mkdir(exist_ok=False)
        save(spec, binding)
        print('Plan', sha(spec), 'new', len(texts))
        return
    if read(spec) != binding:
        raise ValueError('Changed plan')
    if args.encode:
        if sha(spec) != args.encode or path.exists() or manifest.exists() or output.exists():
            raise ValueError('Fresh matching plan required')
        save(manifest, dict(plan=sha(spec), **extract(texts, old, path, binding)))
        print('Manifest', sha(manifest), read(manifest))
        return
    if args.verify and sha(output) != args.verify:
        raise ValueError('Changed result')
    expected = args.evaluate or read(output)['manifest']
    if (sha(manifest) != expected or read(manifest)['plan'] != sha(spec)
            or read(manifest)['features'] != sha(path)):
        raise ValueError('Changed features')
    extra = torch.load(path, map_location='cpu', weights_only=True)
    if list(extra) != texts:
        raise ValueError('Prompt mismatch')
    result = dict(manifest=expected, results=score(prior, fresh, old | extra))
    if args.verify:
        if read(output) != result:
            raise ValueError('Replay drift')
        print('Verified')
    else:
        save(output, result)
    print('Result', sha(output))
    for name, arm in result['results'].items():
        for key, block in arm['updated'].items():
            print(name, key, [block[g]['final_correct'] for g in GROUPS], block['paired'])


if __name__ == '__main__':
    main()
