"""Only the driver imports the synthetic task generator."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from textkeys_1414.train import read,save,digest,SEEDS,answers,scenario as original_scenario
from nametable_1419.train import questions,labels

MAIN = 'restored'
MODES = ('continuous',MAIN,'repeat','zero','other','rotate','empty','half')


def scenario(seed):
    return original_scenario(seed+2800000)


def train():
    src = ROOT.parent/'nametable_1419/results'
    assert digest(src/'fit.json')==read(src/'records.json')['fit.json']
    base = read(src/'fit.json')
    models = {}
    for key,m in base['models'].items():
        tokens = sorted({k[0]+k[2:] for k in m['lookup']})
        models[key] = dict(tokens=tokens,weights=m['shared']['weights'],bank=base['bank'][key])
    return dict(models=models)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    before=time.perf_counter_ns()
    result=train()
    duration=time.perf_counter_ns()-before
    if len(sys.argv)==1:
        assert result==read(ROOT/'results/fit.json')
    else:
        save(Path(sys.argv[1]),'fit.json',result)
        save(Path(sys.argv[1]),'fit-time.json',dict(ns=duration))
    print('Locked instructions',len(result))
