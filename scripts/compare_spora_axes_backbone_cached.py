"""Paired head-only continuation from saved backbone-control feature sets.

All source data are synthetic; no model or personal memory is modified.
"""
import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from scripts.train_spora_evidence_axes import ROOT, digest, load_cases
from scripts.train_spora_axes_seed_factorial import tensor_hash
from spora.research_evidence_axes import AXES, EvidenceAxes, evaluate


def main(args):
    start = time.perf_counter()
    dirs = {k: getattr(args, k).resolve() for k in ('original', 'candidate')}
    output = args.output.resolve()
    runs = (ROOT / 'runs').resolve()
    if output == runs or not output.is_relative_to(runs) or output.exists():
        raise ValueError('Output must be a new directory inside runs')
    reports = {k: json.loads((v / 'result.json').read_text(encoding='utf8')) for k, v in dirs.items()}
    origin, candidate = reports['original'], reports['candidate']
    if [origin['backbone'], candidate['backbone']] != ['original', 'candidate'] or 'paired_comparison' not in candidate:
        raise ValueError('Expected an already verified paired backbone comparison')
    for key in ('data_sha256', 'input_content_sha256', 'case_order', 'feature_shape', 'counts'):
        if origin[key] != candidate[key]:
            raise ValueError(f'Paired metadata mismatch: {key}')
    for key in ('batch_size', 'hidden', 'learning_rate', 'feature_depth', 'pooling'):
        if origin['settings'][key] != candidate['settings'][key]:
            raise ValueError(f'Paired settings mismatch: {key}')
    data = Path(origin['data']).resolve()
    if digest(data) != origin['data_sha256']:
        raise ValueError('Original data changed')
    cases, counts = load_cases(data, 0)
    if [r['id'] for r in cases] != origin['case_order']:
        raise ValueError('Case order changed')
    features = {}
    for name, directory in dirs.items():
        path = directory / 'frozen_features.pt'
        if digest(path) != reports[name]['feature_file_sha256']:
            raise ValueError('Feature file changed')
        saved = torch.load(path, map_location='cpu', weights_only=True)
        x = saved['features'].clone()
        if (saved['backbone'] != name or saved['case_order'] != origin['case_order']
                or saved['data_sha256'] != origin['data_sha256']
                or list(x.shape) != origin['feature_shape']
                or tensor_hash({'features': x}) != reports[name]['feature_tensor_sha256']):
            raise ValueError('Feature metadata or tensor mismatch')
        features[name] = x
    torch.set_num_threads(2)
    split = {name: [i for i, row in enumerate(cases) if row['split'] == name]
             for name in ('train', 'calibration', 'dev')}
    targets = {a: torch.tensor([labels.index(row[a]) for row in cases]) for a, labels in AXES.items()}
    tr = split['train']
    output.mkdir(parents=True, exist_ok=False)
    results, paired = [], {}
    for seed in args.seeds:
        for backbone, x in features.items():
            torch.manual_seed(seed)
            head = EvidenceAxes(x.shape[1], origin['settings']['hidden'])
            initial_hash = tensor_hash(head.state_dict())
            generator = torch.Generator(device='cpu').manual_seed(seed)
            optimizer = torch.optim.AdamW(head.parameters(), lr=origin['settings']['learning_rate'])
            trajectory = []
            for step in range(1, args.steps + 1):
                ix = torch.randint(len(tr), (origin['settings']['batch_size'],), generator=generator)
                indexes = [tr[i] for i in ix.tolist()]
                trajectory.append(indexes)
                logits = head(x[indexes])
                loss = sum(F.cross_entropy(logits[a], targets[a][indexes]) for a in AXES)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if step in args.checkpoints:
                    with torch.inference_mode():
                        scores = head(x)
                    metrics = {}
                    for name, inds in split.items():
                        preds = {a: scores[a][inds].argmax(-1).tolist() for a in AXES}
                        metrics[name] = evaluate([cases[i] for i in inds], preds)
                    path = output / f'{backbone}-{seed}-{step}.pt'
                    torch.save({'state_dict': head.state_dict(), 'backbone': backbone, 'seed': seed,
                                'step': step, 'input_width': x.shape[1], 'hidden': origin['settings']['hidden'],
                                'axes': AXES}, path)
                    results.append({'backbone': backbone, 'seed': seed, 'step': step,
                                    'initial_state_sha256': initial_hash, 'metrics': metrics,
                                    'weights': path.name, 'weights_sha256': digest(path)})
                    print(f'{backbone} seed={seed} step={step} train attitude={metrics["train"]["axes"]["attitude"]["correct"]}', flush=True)
            key = str(seed)
            if key not in paired:
                paired[key] = {'initial': initial_hash, 'trajectory': trajectory}
            elif paired[key] != {'initial': initial_hash, 'trajectory': trajectory}:
                raise RuntimeError('Initialization or sampling trajectory differs across backbones')
    report = {'scope': 'Same synthetic inputs and paired CPU head training; no natural memory integration.',
              'sources': {str(d / 'result.json'): digest(d / 'result.json') for d in dirs.values()},
              'features': {str(d / 'frozen_features.pt'): digest(d / 'frozen_features.pt') for d in dirs.values()},
              'data_sha256': digest(data), 'script_sha256': digest(Path(__file__)), 'counts': counts,
              'settings': {'seeds': args.seeds, 'checkpoints': args.checkpoints, 'threads': 2,
                           'batch_size': origin['settings']['batch_size'], 'hidden': origin['settings']['hidden'],
                           'learning_rate': origin['settings']['learning_rate']},
              'results': results, 'wall_seconds': time.perf_counter() - start,
              'limitations': ['Synthetic, repeatedly inspected development data; no independent natural-dialogue evaluation.',
                              'Readout depends on head architecture and optimization budget, not intrinsic semantic capability.',
                              'Original/candidate comparison includes parent checkpoint and recurrent attention changes; no parent-only arm.',
                              'Raw predictions only; no threshold optimization or write authorization.']}
    (output / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'Completed {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', default=[17461, 17462, 17463])
    parser.add_argument('--checkpoints', type=int, nargs='+', default=[150, 300, 600])
    args = parser.parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or not args.checkpoints or min(args.checkpoints) < 1:
        parser.error('Need unique seeds and positive checkpoints')
    args.checkpoints = sorted(set(args.checkpoints))
    args.steps = max(args.checkpoints)
    main(args)
