"""Recompute personal weights and all comparisons for T1154 through T1156."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME))
import numpy as np

STUDIES={1154:'cue1154',1155:'recall1155',1156:'latent1156'}


def data(file):
    return json.loads((HOME/file).read_bytes())


def reproduce(number,index):
    study=importlib.import_module(STUDIES[number])
    context={k:np.asarray(x) for k,x in data(f'context_weights{index}.json')['context'].items()}
    record,personal=study.evaluate(index,context,check=True)
    assert record==data(f'report_{number}.json')[index],(number,index,'scores')
    assert personal==data(f'personal_{number}_{index}.json'),(number,index,'weights')
    for g,group in record['groups'].items():
        cases=group['cases']
        if number==1156:
            cases=cases['steady']+cases['switch']
        assert len(cases)==(8 if number==1156 else 4)
        for case in cases:
            assert len({(v['visible'],v['calls'],v['refresh']) for v in case.values()})==1
            for v in case.values():
                assert v['errors']==v['waiting']+v['damage_time']+v['initial_time']
        print(f'T{number} index={index} {g} matched {len(cases)} cases and personal weights. Relative criteria met: {group["passed"]}')


if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=int,choices=tuple(STUDIES))
    parser.add_argument('--index',type=int,choices=range(3))
    args=parser.parse_args()
    for number in (STUDIES if args.study is None else [args.study]):
        for i in (range(3) if args.index is None else [args.index]):
            reproduce(number,i)
