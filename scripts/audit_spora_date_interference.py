"""Cross centering and supervision sets on sealed date windows; no model selection."""
import argparse
from pathlib import Path

from scripts import probe_spora_date_windows as study

trial, torch, sha, read, save = study.trial, study.torch, study.sha, study.read, study.save
SOURCE = study.ROOT/'runs/research/spora-date-windows-v1-20261216'
PIN = 'ed1a505fddccfe58238b2b2dc66281c11d971bac4da6aba727fe6bc33ab6ae70'


def plan():
    manifest = read(SOURCE/'manifest.json')
    if (sha(SOURCE/'result.json') != PIN or read(SOURCE/'result.json')['manifest'] != sha(SOURCE/'manifest.json')
            or manifest['features'] != sha(SOURCE/'features.pt') or manifest['plan'] != sha(SOURCE/'plan.json')
            or read(SOURCE/'plan.json') != study.plan()):
        raise ValueError('Parent changed')
    return dict(parent=PIN, script=sha(Path(__file__)), diagnostic=True,
                decision='Cross seed and updated centering sets with seed and updated supervised rows. '
                         'Keep updated intent fixed. Compare losses and recoveries, no promotion.')


def cross(x, roles, centers, fit):
    center = x[centers].flatten(0, 1).mean(0)
    pred, head = trial.classify(x-center, roles, fit, 2, False)
    head['center'] = trial.spans.base.digest(center.numpy().tobytes())
    return pred, head


def evaluate():
    rows, bank, texts = study.prepare_inputs()
    extra = torch.load(SOURCE/'features.pt', map_location='cpu', weights_only=True)
    if list(extra) != texts:
        raise ValueError('Changed feature order')
    bank.update(extra)
    x = torch.stack([torch.stack([bank[s] for s in study.views.windows(r[1])]) for r in rows])
    targets = [r[2] for r in rows]
    saved = read(SOURCE/'result.json')['results']['window']
    groups = list(dict.fromkeys(r[0] for r in rows))
    if [r[0] for r in rows] != [g for g in groups for r in rows if r[0] == g]:
        raise ValueError('Split order changed')
    intent = [v for g in groups for v in saved['updated']['metrics'][g]['intent']]
    active = {stage: [i for i, r in enumerate(rows) if r[0] in splits] for stage, splits in
              [('seed', ('seed',)), ('updated', ('seed', 'added'))]}
    results = {}
    for center, c in active.items():
        for supervision, fit in active.items():
            pred, head = cross(x, targets, c, fit)
            if center == supervision:
                ref = saved[center]
                if head != ref['role'] or pred != [p for g in groups for p in ref['metrics'][g]['roles']]:
                    raise ValueError('Endpoint drift')
            metrics = trial.metric(rows, pred, intent)
            results[center+'_'+supervision] = dict(role=head, metrics=metrics)
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--run')
    mode.add_argument('--verify')
    args = cli.parse_args()
    torch.set_num_threads(6)
    binding = plan()
    spec, output = args.root/'plan.json', args.root/'result.json'
    if args.prepare:
        args.root.mkdir(exist_ok=False)
        save(spec, binding)
        print('Plan', sha(spec))
        return
    if read(spec) != binding or (args.run and (sha(spec) != args.run or output.exists())):
        raise ValueError('Expected a matching plan and fresh output')
    if args.verify and sha(output) != args.verify:
        raise ValueError('Changed result')
    result = dict(plan=sha(spec), results=evaluate())
    if args.verify:
        if read(output) != result:
            raise ValueError('Replay drift')
        print('Verified')
    else:
        save(output, result)
    print('Result', sha(output))
    for mode, arm in result['results'].items():
        print(mode, {g: m['final_correct'] for g, m in arm['metrics'].items()})


if __name__ == '__main__':
    main()
