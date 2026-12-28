"""Bind four unfamiliar spans to two moving addresses through binary answers."""
from pathlib import Path
from itertools import product
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from modifier_1283.train import stream,history,parent,encode,segment,terms,clause,read,save,digest
from reader_1269.train import archive
from compose_1277.learner import build,ask

MAIN='exact'
WORDS=('防止','忘记','先了解再','在免提模式下')
SIGNS=list(product((-1,1),repeat=4))


def previous(key):
    p=ROOT.parent/'modifier_1283/results'
    assert digest(p/key)==read(p/'records.json')[key]
    return read(p/key)


def records(training):
    states=[]
    for seed,cue in ([(282000,34)] if training else product((282000,283000),(34,35))):
        doc=archive('response_1267' if training else 'cycle_1268',f'{seed}-c{cue}.json.gz')
        for episode,trial in enumerate(doc['rows']):
            positions=[r['item'] for r in trial['steps'][12:14]]
            assert len(set(positions))==2
            gold={}
            for step,r in enumerate(trial['steps'],1):
                gold[r['item']]=r['receipt']
                if step<12:
                    continue
                readout=r['read']
                vals=[]
                for i in positions:
                    assert i in gold and min(readout['coverage'][i+4])>.99
                    vals.append(int(np.asarray(readout['score'][i+4]).sum(0).argmax()))
                if step==12:
                    initial=vals.copy()
                states.append(dict(key=[seed,cue,episode,step],positions=positions,read=vals+[-1],
                                   initial=initial+[-1],truth=[gold[i] for i in positions]+[-1]))
    return states


def lessons(action):
    row=stream()[0]['old'][28]
    a,b=[s[2:] for s in row['text'][:-1].split('，')]
    verb='说' if action=='say' else '跳过'
    return ['这项要'+p+verb+a+'，这项别'+p+verb+b+'。' for p in WORDS]


def observe(texts,source,spec):
    rule=spec['rules'][spec['adaptive'][-1][0]]
    _,z=encode(texts,[],source)
    observations=[]
    for i,t in enumerate(texts):
        a,b=t[:-1].split('，')
        v=segment(a,spec['weights'],rule,'local')
        assert v==segment(b,spec['weights'],rule,'local')
        sign=clause(a,spec['weights'],rule)
        assert sign and sign==-clause(b,spec['weights'],rule)
        observations.append((v,sign,*map(int,z[i].argmax(1))))
    return observations


def options(observed,addresses):
    return [[addr[l if candidate[i]*s>0 else r] for candidate in SIGNS]
            for addr in addresses for i,(_,s,l,r) in enumerate(observed)]


def responses(states,code,action,world):
    use=(action=='say')==(code[int(action=='skip')]=='n')
    return [state['truth'][int((pol>0)!=use)] for state in states for pol in world]


def updates(obs,ids):
    return {v:next(iter(vals)) if len(vals)==1 else 0
            for i,(v,*_) in enumerate(obs) for vals in [{SIGNS[j][i] for j in ids}]}


def shared(obs,theta,trace,states):
    examples=[]
    for j,value,reply in trace:
        raw,sign,l,r=obs[j%4]
        pair=[states[j//4]['read'][a] for a in (l,r)]
        assert value in pair and pair[0]!=pair[1]
        target=1 if (value==pair[0])==reply else -1
        examples.append((terms(raw),target*sign))
    words=sorted(set(theta)|{w for c,y in examples for w in c})
    x=np.array([[c[w] for w in words] for c,y in examples],float)
    y=np.array([y for c,y in examples])
    w=np.array([theta.get(k,0.) for k in words])
    for _ in range(120):
        w+=.25*x.T@(y/(1+np.exp(y*(1+x@w))))/len(y)
    return dict(zip(words,w.tolist()))


def train():
    states=records(True)
    source=parent('fit.json')
    rules=history('fit.json')
    prior=previous('fit.json')
    result={}
    for name,old in prior.items():
        task,order,code,action=name.split('/')
        spec=rules[name.rsplit('/',1)[0]]
        obs=observe(lessons(action),source['extended/'+task],spec)
        matrix=options(obs,[s['read'] for s in states])
        tree=build(matrix)
        worlds=[]
        for choice in SIGNS:
            gold=responses(states,code,action,choice)
            worlds.append(ask(tree,lambda i,v:gold[i]==v))
        truth=responses(states,code,action,(-1,-1,1,1))
        path=ask(tree,lambda i,v:truth[i]==v)
        fixed=[]
        for start in range(0,len(matrix),4):
            keep=set(range(16))
            trace=[]
            for i in range(start,start+4):
                v=states[start//4]['read'][obs[i%4][2]]
                trace.append([i,v,v==truth[i]])
                keep={k for k in keep if (matrix[i][k]==v)==(v==truth[i])}
            fixed.append(dict(trace=trace,kept=sorted(keep)))
        tied=[s for s in states if s['read'][0]==s['read'][1]]
        assert tied
        control=ask(build(options(obs,[s['read'] for s in tied])),lambda i,v:True)
        result[name]=dict(active=path,worlds=worlds,rotations=fixed,tied=control,exact=updates(obs,path['kept']),
                          fixed=updates(obs,fixed[0]['kept']),
                          shared=shared(obs,old['models']['local'],path['trace'],states))
    return dict(states=states,paths=result)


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
    print('Locked grounded paths',len(result['paths']))
