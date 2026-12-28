"""Freeze the chosen inquiries and the resulting hypotheses before scoring."""
import sys
import time
from pathlib import Path
from itertools import product
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from condition_1273.train import archive,read,save,digest,encode,answer,parameters,MEMBERS,RULES
from learner import choose,update

MAIN=('1','2')
TASKS=('native','cross','exclude')
MODES=('active','first','none','partial','wide')


def stream(test):
    seed=283000 if test else 282000
    for layout in ([34,35] if test else [35]):
        doc=archive('offset_1272',f'{seed}-c{layout}.json.gz')
        old=doc['questions'][:6]
        items=doc['questions'][6:24]
        extra=[list(q) for q in product(range(16,20),range(24,28),(34,35)) if list(q) not in items+old]
        assert len(extra)==8
        for j in ([2,3] if test else [0,1]):
            bank={}
            for t,e in enumerate(doc['rows'][j]['steps'],1):
                bank[e['item']]=e['receipt']
                z=e['read']
                pool=[(i,items[i],z['score'][i+6]) for i in sorted(bank) if sum(z['coverage'][6+i])>1.98]
                for k,q in enumerate(old+extra if test else old):
                    key=f'{layout}-{j}-{t:02}-{k:02}'
                    yield key,q,pool,items,dict(bank)


def gold(q,items,bank,task):
    cue=q[2] if task=='native' else 69-q[2]
    axis=int(cue==34)
    labels=[label for i,label in bank.items() if items[i][2]==cue and items[i][axis]==q[axis]
            and (task!='exclude' or items[i][:2]!=q[:2])]
    if len(labels)==len(set(labels))==3:
        return 6-sum(labels)


def predictions(q,pool,params,rules):
    raw=encode(q,pool,params[0])
    return [answer([v for _,c,v in raw if c in MEMBERS[r]],params) for r in rules]


def propose(examples,params,rules):
    matrix=[predictions(q,pool,params,rules) for _,q,pool in examples]
    i=choose(matrix)
    return dict(rules=rules,index=i,matrix=matrix,keys=[x[0] for x in examples])


def observe(proposal,feedback,mode):
    k=0 if mode=='first' else proposal['index']
    received=mode!='none' and not (mode=='partial' and feedback is None)
    return dict(asked=None if mode=='none' else k,received=received,
                reply=feedback if received else None,
                kept=update(proposal['rules'],proposal['matrix'][k],received,feedback))


def train():
    old=archive('condition_1273','fit.json')
    samples=list(stream(False))
    models={}
    for n in MAIN:
        params=parameters(n)
        models[n]={}
        for cue in ['34','35']:
            source=[r for r in samples if str(r[1][2])==cue]
            assert len(source)==216
            public=[(k,q,pool) for k,q,pool,_,_ in source]
            prior=sorted({r for v in old[n].values() for r,loss in v[cue]['errors'].items() if loss==0})
            small=propose(public,params,prior)
            wide=propose(public,params,list(RULES))
            states={}
            for task in TASKS:
                states[task]={}
                for mode in MODES:
                    p=wide if mode=='wide' else small
                    index=0 if mode=='first' else p['index']
                    _,q,_,items,bank=source[index]
                    response=None if mode=='none' else gold(q,items,bank,task)
                    states[task][mode]=observe(p,response,mode)
            models[n][cue]=dict(small=small,wide=wide,states=states)
    return models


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
    print('Questions frozen',[(n,c,x['small']['index']) for n,a in result.items() for c,x in a.items()])
