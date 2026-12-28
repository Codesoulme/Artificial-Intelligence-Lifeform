"""Separate question selection and the simulated source of replies."""
from pathlib import Path
import time
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from condition_1273.train import parameters,encode,answer,MEMBERS,archive,read,digest,save
from learner import concrete,inquire

MAIN=('1','2')
TASKS=('native','cross','exclude')
PRIOR=('small','wide')


def pool(cue):
    for layout in (35,34):
        doc=archive('offset_1272',f'282000-c{layout}.json.gz')
        q=doc['questions']
        for j,ep in enumerate(doc['rows'][:2]):
            bank={}
            for t,e in enumerate(ep['steps'],1):
                bank[e['item']]=e['receipt']
                obs=e['read']
                entries=[(i,q[6+i],obs['score'][6+i]) for i in sorted(bank) if sum(obs['coverage'][6+i])>1.98]
                for k in range(6):
                    if q[k][2]!=cue:
                        continue
                    truths={}
                    for task in TASKS:
                        label=cue if task=='native' else 69-cue
                        axis=int(label==34)
                        found=[v for i,v in bank.items() if q[6+i][2]==label and q[6+i][axis]==q[k][axis]
                               and (task!='exclude' or q[6+i][:2]!=q[k][:2])]
                        truths[task]=6-sum(found) if len(found)==len(set(found))==3 else None
                    yield f'{layout}-{j}-{t:02}-{k:02}',q[k],entries,truths


def train():
    prior=archive('query_1274','fit.json')
    result={}
    for n in MAIN:
        params=parameters(n)
        for cue in (34,35):
            data=list(pool(cue))
            assert len(data)==432
            evidence=[encode(q,entries,params[0]) for _,q,entries,_ in data]
            for size in PRIOR:
                p=prior[n][str(cue)][size]
                rules=p['rules']
                matrix=[[answer([v for _,code,v in bag if code in MEMBERS[r]],params) for r in rules]
                        for bag in evidence]
                assert p['keys']==[k for k,*_ in data[:216]] and p['matrix']==matrix[:216]
                for task in TASKS:
                    def source(i):
                        return data[i][3][task]
                    def binary(i,value):
                        return source(i)==value
                    row=result[f'{n}/{cue}/{size}/{task}']={}
                    row['concrete']=concrete(matrix,source,p['index'],216)
                    for method,width in [('single',1),('triple',3)]:
                        clean=inquire(matrix[:216],binary,width)
                        runs=row[method]={'clean':clean}
                        for pos in range(clean['n']):
                            runs[str(pos)]=inquire(matrix[:216],binary,width,pos)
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
    print('Locked feedback paths',len(result))
