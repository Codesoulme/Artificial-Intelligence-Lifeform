"""Select fast arrays for paired interventions."""
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,archive,SEEDS
MAIN='live'
GROUPS=('F1','F2','U1','U2')


def train():
    swaps={'none':[],'all':list(GROUPS)}
    for label in GROUPS:
        swaps[label]=[label]
        swaps['except'+label]=[name for name in GROUPS if name!=label]
    return dict(swaps=swaps,lessons=archive('retest_1364','fit.json'))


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
