"""Information floors and paired online outcomes. Evaluation never refits thresholds."""
from pathlib import Path
from collections import defaultdict
import time
import sys
from train import read,save,digest,ROOT,SEEDS,MAIN,NAMES,METHODS,np,material


def bounds(a,b,y,lag):
    ans=dict(binary=0,cost=0,full=0,ambiguous=0,example=None)
    prefix=np.zeros(len(y),dtype=np.int64)
    history=[]
    for i in range(y.shape[1]):
        prefix=prefix*4+2*a[:,i]+b[:,i]
        if i>=lag+2:
            history.append(prefix.copy())
    for j,codes in enumerate(history):
        i=j+lag+2
        for mode,col in [('current',codes),('full',history[-1])]:
            buckets=defaultdict(lambda:[[],[]])
            for row,(key,t) in enumerate(zip(col,y[:,i])):
                buckets[key][int(t)].append(row)
            for zero,one in buckets.values():
                low=min(len(zero),len(one))
                if mode=='full':
                    ans['full']+=low
                    if low and ans['example'] is None:
                        ans['example']=dict(step=i+1,zero=zero[0],one=one[0])
                else:
                    ans['binary']+=low
                    ans['cost']+=min(low*4,len(zero)+len(one))
                    ans['ambiguous']+=int(low>0)*(len(zero)+len(one))
    return ans


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))['records']
        prior=read(ROOT.parent/'peer_1315'/'results'/(seed+'.json.gz'))['records']
        for lag in (0,8):
            a,b,y=material(fit,lag)
            for mode,z in [('independent',b),('shared',a)]:
                def predict(x,table):
                    return np.asarray([table[''.join(map(str,r))] for r in x])
                probs={m:predict(a+z,data[str(lag)][m]) for m in NAMES}
                old=prior[str(lag)]['peer']
                probs['peer']=.5*(predict(a,old)+predict(z,old))
                acts={}
                for m,prob in probs.items():
                    for suffix,cut in [('',.25),('_old',.2)]:
                        acts[m+suffix]=np.where(prob>=1-cut,1,np.where(prob<=cut,0,-1))[:,-10:].tolist()
                w=a[:,-10:]
                acts['last']=w.tolist()
                acts['agree']=np.where(w==z[:,-10:],w,-1).tolist()
                floor=bounds(a,z,y,lag)
                floor['symmetric']=bounds(np.minimum(a,z),np.maximum(a,z),y,lag)['cost']
                rows[f'{seed}/{lag}/{mode}']=dict(acts=acts,bounds=floor)
    return rows


def measure(truth,action):
    miss=int((action<0).sum())
    wrong=int(((action>=0)&(action!=truth)).sum())
    return dict(total=int(truth.size),correct=int(truth.size)-miss-wrong,wrong=wrong,defer=miss,cost=4*wrong+miss)


def score(rows,fit):
    groups={}
    checks={}
    _,_,y=material(fit,0)
    now=y[:,2:]!=y[:,1:-1]
    recent=y[:,1:-1]!=y[:,:-2]
    masks=dict(all=now|~now,first=now,second=recent,other=~(recent|now))
    assert not (now&recent).any()
    for key,r in rows.items():
        groups[key]=dict(bounds=r['bounds'],methods={})
        for m,values in r['acts'].items():
            p=np.asarray(values)
            groups[key]['methods'][m]={k:measure(y[:,2:][mask],p[mask]) for k,mask in masks.items()}
    for seed in map(str,SEEDS):
        for lag in (0,8):
            k=f'{seed}/{lag}/'
            g=groups[k+'independent']['methods']
            z=g[MAIN]['all']
            base=g['agree']['all']['cost']
            ideal=groups[k+'independent']['bounds']['cost']
            checks[k+'better']=z['cost']<min(base,g['direct']['all']['cost'],g['peer']['all']['cost'])
            checks[k+'gap']=2*z['cost']<=base+ideal
            shared=groups[k+'shared']['methods']
            checks[k+'copy']=shared[MAIN]['all']['cost']<=shared['last']['all']['cost']
    return dict(groups=groups,checks=checks,keep=all(checks.values()))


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
