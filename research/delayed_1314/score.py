"""Count unavoidable binary label errors and separate them from online decisions."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import sys
import time
from train import read,save,digest,ROOT,SEEDS,MAIN,METHODS,generate,np,delayed


def decide(v):
    return 0 if v<=.2 else 1 if v>=.8 else -1


def ambiguity(family):
    records=[]
    if family=='multi':
        for v,s,g,d,e in product(range(2),range(3,6),range(2,5),range(1,4),range(1,4)):
            records.append(([v,s,g,d,e],*generate(v,[(s,d),(s+g,e)],11)))
    else:
        for v,s,d in product(range(2),range(4,8),range(4)):
            records.append(([v,s,d],*generate(v,[(s+int(family),d)],11)))
    errors=0
    full=0
    prefix=0
    example=None
    for i in range(9):
        groups=defaultdict(list)
        before=defaultdict(list)
        for spec,x,y in records:
            errors+=int(delayed(np.array(x)[:,None])[i,0]!=y[i])
            groups[tuple(x)].append((spec,y[i]))
            before[tuple(x[:i+3])].append(y[i])
        for obs,batch in groups.items():
            zero=[spec for spec,v in batch if v==0]
            one=[spec for spec,v in batch if v==1]
            full+=min(len(zero),len(one))
            if zero and one and example is None:
                example=dict(step=i+1,obs=list(obs),zero=zero[0],one=one[0])
        prefix+=sum(min(sum(v),len(v)-sum(v)) for v in before.values())
    return dict(total=9*len(records),wrong=errors,full=full,delay=prefix,example=example)


def evaluate(fit,root=ROOT/'results'):
    out={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))
        actions={}
        for key,bits in fit.items():
            a={m:list(map(decide,v[key])) for m,v in data['records'].items()}
            seq=[bits[0]]*2+bits
            sums=[sum(seq[j:j+3]) for j in range(len(bits))]
            a.update(last=bits,vote=[int(s>=2) for s in sums],agree=[s//3 if s in (0,3) else -1 for s in sums])
            actions[key]=a
        out[seed]=dict(actions=actions,gaps=data['gaps'])
    return dict(labels={k:ambiguity(k) for k in ('0','2','multi')},runs=out)


def sections(name,bits):
    seg=name.split('/')
    if len(seg)==1:
        return [('steady',v) for v in bits]
    if seg[0]=='multi':
        v,s,g,d,e=map(int,seg[1:])
        obs,truth=generate(v,[(s,d),(s+g,e)],len(bits))
        assert obs==bits
        return [(f'multi/{s}/{g}',v0) for v0 in truth[s-1:]]
    if seg[0]=='long':
        return [('long',int(seg[1]))]*7
    v,s,k=seg
    target=int(v)^int(k=='change')
    return [(f'{s}/amb' if j<2 else f'{s}/{k}',target) for j in range(7)]


def score(rows,fit):
    labels=rows['labels']
    checks={'labels':labels['0']['wrong']==labels['2']['wrong']==0}
    groups={}
    for seed,run in rows['runs'].items():
        checks[seed+'/same']=max(run['gaps'].values())<=1e-9
        for key,values in run['actions'].items():
            block=sections(key,fit[key])
            for m,preds in values.items():
                for (tag,y),x in zip(block,preds[-len(block):],strict=True):
                    z=groups.setdefault(seed+'/'+tag,{}).setdefault(m,dict(total=0,correct=0,wrong=0,defer=0,cost=0))
                    z['total']+=1
                    z['defer' if x<0 else 'correct' if x==y else 'wrong']+=1
                    z['cost']+=1 if x<0 else 4*int(x!=y)
    for key,methods in groups.items():
        v=methods[MAIN]
        if key.endswith('steady'):
            checks[key]=not v['wrong'] and 20*v['correct']>=19*v['total']
        elif '/multi/' in key:
            checks[key]=100*v['wrong']<=v['total'] and v['cost']<=methods['agree']['cost']
        elif not key.endswith('/long'):
            checks[key]=v['defer']==8 if key.endswith('/amb') else v['correct']>=9
    return dict(groups=groups,labels=labels,checks=checks,keep=all(checks.values()))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    model=read((Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')/'fit.json')
    rows=evaluate(model,Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')
    doc=score(rows,model)
    duration=time.perf_counter_ns()-start
    if len(sys.argv)==1:
        root=ROOT/'results'
        assert rows==read(root/'decisions.json.gz') and doc==read(root/'score.json')
        assert all(digest(root/k)==v for k,v in read(root/'records.json').items())
    else:
        root=Path(sys.argv[1])
        save(root,'decisions.json.gz',rows)
        save(root,'score.json',doc)
        save(root,'score-time.json',dict(ns=duration))
    print('Checked response transfer',doc['keep'])
