"""Learn by asking for binary feedback. Full labels are used only in the oracle arm."""
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
sys.path.append(str(ROOT.parent/'verdict_1275'))
from verdict_1275.train import pool,parameters,encode,answer,MEMBERS,archive,read,digest,save,MAIN,TASKS
from verdict_1275.learner import inquire

RULES=sorted(MEMBERS)
POOLS={'shift':(0,216),'aligned':(216,432),'both':(0,432)}


def partition(matrix):
    groups={}
    for i,column in enumerate(zip(*matrix,strict=True)):
        groups.setdefault(column,[]).append(i)
    return list(groups.values())


def fixed(matrix,callback):
    kept=list(range(len(RULES)))
    steps=[]
    for i in range(8):
        bit=callback(i,0)
        kept=[j for j in kept if (matrix[i][j]==0)==bit]
        steps.append(dict(queries=[[i,0,bit,False]],kept=kept))
    return dict(kept=kept,n=8,steps=steps)


def train():
    result={}
    for cue in (34,35):
        data=list(pool(cue))
        assert len(data)==432
        for n in MAIN:
            params=parameters(n)
            bags=[encode(q,entries,params[0]) for _,q,entries,_ in data]
            matrix=[[answer([v for _,c,v in bag if c in MEMBERS[r]],params) for r in RULES] for bag in bags]
            for name,(start,end) in POOLS.items():
                base=result[f'{n}/{cue}/{name}']=dict(classes=partition(matrix[start:end]))
                columns=matrix[start:end]
                for task in TASKS:
                    def feedback(i,v):
                        return data[i+start][-1][task]==v
                    row=base[task]={}
                    row['active']=inquire(columns,feedback,1)
                    if name=='both':
                        row['robust']=inquire(columns,feedback,3)
                        row['fixed']=fixed(columns,feedback)
                    truth=tuple(d[-1][task] for d in data[start:end])
                    kept=[i for i,column in enumerate(zip(*columns,strict=True)) if column==truth]
                    assert kept and kept in base['classes']
                    assert all(set(kept)<=set(r['kept']) for r in row.values())
                    row['full']=dict(n=len(columns)*4,kept=kept)
    return result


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
    print('Locked overlaps and feedback paths',len(result))
