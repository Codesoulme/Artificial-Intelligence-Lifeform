"""Only the four response signs address memory. Historical examples are absent from the reader."""
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from signature_1296.train import SEEDS,read,save,digest,views,ask,teacher

MAIN='live'


def address(bits):
    return sum(b<<(3-i) for i,b in enumerate(bits))


def train():
    root=ROOT.parent/'signature_1296/results'
    assert digest(root/'fit.json')==read(root/'records.json')['fit.json']
    source=read(root/'fit.json')
    domains=[]
    for c in (0,2):
        v=views(source,c,'logits')
        q1=ask(v,[])
        q2=ask(v,[(q1,None)])
        [missing]=[i for i in range(4) if v[i+1] not in [v[0],v[q1+1],v[q2+1]]]
        case=source['cases'][c]
        domains.append(dict(bits=v,objects=[case['support']]+case['pool']+case['test'],
                            teach=[0,q1+1,q2+1],later=[missing+1,q1+1]))
    return domains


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
    print('Locked write decisions',len(result))
