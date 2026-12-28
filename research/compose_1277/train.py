"""Construct new questions strictly from previously taught symbols."""
from pathlib import Path
from itertools import product
import sys
import time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from condition_1273.train import parameters,encode,answer,MEMBERS,archive,read,digest,save
from learner import build,ask

RULES=sorted(MEMBERS)
MAIN=('1','2')
TASKS=('native','cross','exclude')
MODES=('original','generated','mixed')


def compose(items,old):
    known=set(items)
    columns=[sorted(set(col)) for col in zip(*known,strict=True)]
    return [q for q in product(*columns) if q not in known and q not in old]


def scenarios():
    for layout in (35,34):
        doc=archive('offset_1272',f'282000-c{layout}.json.gz')
        old=list(map(tuple,doc['questions'][:6]))
        items=list(map(tuple,doc['questions'][6:24]))
        for j,ep in enumerate(doc['rows'][:2]):
            bank={}
            for t,e in enumerate(ep['steps'],1):
                obs=e['read']
                bank[items[e['item']]]=e['receipt']
                pool=[(i,x,obs['score'][i+6]) for i,x in enumerate(items)
                      if x in bank and sum(obs['coverage'][i+6])>1.98]
                for q in old+compose(bank,old):
                    yield [layout,j,t,*q],q,pool,dict(bank),q in old,q in items


def oracle(q,known,task):
    source=q[2] if task=='native' else 69-q[2]
    axis=int(source==34)
    evidence=[y for x,y in known.items() if x[2]==source and x[axis]==q[axis]
              and (task!='exclude' or x[:2]!=q[:2])]
    if len(evidence)==len(set(evidence))==3:
        return 6-sum(evidence)


def train():
    result={}
    events=list(scenarios())
    for n in MAIN:
        params=parameters(n)
        for cue in (34,35):
            raw=[e for e in events if e[1][2]==cue]
            original=[e for e in raw if e[4]]
            new=[e for e in raw if not e[4]]
            assert len(original)==432 and new
            order=original+new
            matrix=[]
            for _,q,pool,*_ in order:
                bag=encode(q,pool,params[0])
                matrix.append([answer([v for _,c,v in bag if c in MEMBERS[r]],params) for r in RULES])
            spec=result[f'{n}/{cue}']=dict(keys=[z[0] for z in order],matrix=matrix,
                                        future=sum(int(z[-1]) for z in new))
            for mode,idx in zip(MODES,[slice(432),slice(432,None),slice(None)],strict=True):
                examples=order[idx]
                columns=matrix[idx]
                tree=build(columns)
                paths={}
                for j,r in enumerate(RULES):
                    paths[r]=ask(tree,lambda i,v:columns[i][j]==v)
                    assert paths[r]['kept']==[k for k in range(27) if all(row[k]==row[j] for row in columns)]
                for task in TASKS:
                    def feedback(i,v):
                        _,q,_,known,*_=examples[i]
                        return oracle(q,known,task)==v
                    paths[task]=ask(tree,feedback)
                spec[mode]=dict(tree=tree,paths=paths)
            repairs=[]
            for leaf in sorted({tuple(spec['original']['paths'][r]['kept']) for r in RULES}):
                if len(leaf)>1:
                    sub=build([[row[j] for j in leaf] for row in matrix[432:]])
                    repairs.append(dict(leaf=list(leaf),first=sub.get('query')))
            spec['repairs']=repairs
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
    print('Locked adaptive question trees',len(result))
