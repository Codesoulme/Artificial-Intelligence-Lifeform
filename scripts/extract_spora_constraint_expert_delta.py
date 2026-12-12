"""Extract only the 19 ordinary dialogue residual tensors from a checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from spora.language_training import atomic_save


LAYERS = (0, 1, 2, 3, 4, 6, 7, 8, 10, 11, 13, 14, 15, 16, 18, 20, 23, 25, 26)
FORMAT = 'spora-constraint-expert-delta-v1'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(checkpoint, rank=16):
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    residual_specs = {
        spec['index']: spec
        for spec in payload['metadata'].get('residuals', ())
    }
    weights = {}
    for index in LAYERS:
        spec = residual_specs.get(index)
        if (
            spec is None
            or spec.get('ordinary_only') is not True
            or spec.get('rank', 16) != rank
        ):
            raise ValueError(f'Layer {index} is not a rank-{rank} ordinary dialogue residual')
        for part in ('down', 'up'):
            key = f'residual/{index}/{part}'
            tensor = payload['tensors'].get(key)
            if tensor is None or not bool(torch.isfinite(tensor).all()):
                raise ValueError(f'Missing or invalid tensor {key}')
            weights[key] = tensor.detach().float().cpu()
    return {
        'format': FORMAT,
        'layers': LAYERS,
        'rank': rank,
        'source_checkpoint': str(checkpoint),
        'source_sha256': digest(checkpoint),
        'weights': weights,
    }


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    payload = extract(args.checkpoint, args.rank)
    atomic_save(payload, args.output)
    print(json.dumps({
        'layers': len(payload['layers']),
        'tensors': len(payload['weights']),
        'source_sha256': payload['source_sha256'],
    }))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--rank', type=int, default=16)
    main(parser.parse_args())
