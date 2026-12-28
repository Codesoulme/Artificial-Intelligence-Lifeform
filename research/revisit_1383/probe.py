"""Evaluate both meanings of the identical visible tree, conditioned only on the selected binding."""
from pathlib import Path
import sys

import numpy as np
from train import DEPTHS, read, save, paired_layouts
from worlds_1381.probe import generate, cases, traverse


def test(index, seed, record, fit):
    scene = paired_layouts(index,fit['known'])[0]
    states = cases(index,scene)
    queries = {str(depth):generate(seed+80000,index,depth,scene['symbols']) for depth in DEPTHS}
    outputs = []
    for path in record['paths']:
        responses = {}
        for mode, result in path.items():
            addresses = result['binding']
            if addresses is None:
                responses[mode] = None
                continue
            theta = np.eye(6)[addresses].ravel().tolist()+fit['theta'][36:]
            responses[mode] = {key:traverse(states,ops,leaves,theta)
                               for key,(ops,leaves) in queries.items()}
        outputs.append(responses)
    return outputs


def run(dest, seed, fit):
    results = [test(index, seed, row, fit) for index,row in enumerate(fit['records'])]
    save(dest,str(seed)+'.json.gz',dict(seed=seed,results=results))
    print('Queried hidden layout pairs',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    destination, _, _, number, _, config = sys.argv[1:]
    run(Path(destination),int(number),read(Path(config)))
