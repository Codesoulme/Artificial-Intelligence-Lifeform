"""Information floors and paired online outcomes. Evaluation never refits thresholds."""
from pathlib import Path
from collections import defaultdict
import time
import sys
from train import read,save,digest,ROOT,SEEDS,MAIN,NAMES,features,np,material


def bounds(a,b,y):
    result={}
    for name in NAMES:
        histories=[b'']*len(y)
        counts=defaultdict(lambda:[0,0])
        for i,step in enumerate(features(a,b,name)):
            for r,row in enumerate(step.astype(np.int8)):
                if histories[r] or row.any():
                    histories[r]+=row.tobytes()
                if i>=y.shape[1]-10:
                    counts[histories[r]][y[r,i]^a[r,0]]+=1
        result[name]=sum(min(sum(pair),4*min(pair)) for pair in counts.values())
    return result


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))['records']
        prior=read(ROOT.parent/'fusion_1316'/'results'/(seed+'.json.gz'))['records']
        for lag in (0,8):
            a,b,y=material(fit,lag)
            for mode,z in [('independent',b),('shared',a)]:
                def predict(x,table):
                    return np.asarray([table[''.join(map(str,r))] for r in x])[:,-10:]
                probs={m:predict(2*a+z,data[str(lag)][m]) for m in NAMES}
                probs['fusion']=predict(a+z,prior[str(lag)]['corrected'])
                acts={m:np.where(p>=.75,1,np.where(p<=.25,0,-1)).tolist() for m,p in probs.items()}
                w=a[:,-10:]
                acts['last']=w.tolist()
                acts['agree']=np.where(w==z[:,-10:],w,-1).tolist()
                original=material(fit,0)
                ref=2*original[0]+original[int(mode=='independent')]
                shift={m:float(np.max(abs(probs[m]-predict(ref,data['0'][m])))) for m in NAMES}
                rows[f'{seed}/{lag}/{mode}']=dict(acts=acts,bounds=bounds(a,z,y),shift=shift)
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
        groups[key]=dict(bounds=r['bounds'],shift=r['shift'],methods={})
        for m,values in r['acts'].items():
            p=np.asarray(values)
            groups[key]['methods'][m]={k:measure(y[:,2:][mask],p[mask]) for k,mask in masks.items()}
    for seed in map(str,SEEDS):
        for lag in (0,8):
            k=f'{seed}/{lag}/'
            g=groups[k+'independent']['methods']
            z=g[MAIN]['all']
            base=g['agree']['all']['cost']
            ideal=groups[k+'independent']['bounds']['track_clock']
            checks[k+'better']=z['cost']<min(g['pool']['all']['cost'],g['fusion']['all']['cost'])
            checks[k+'gap']=2*z['cost']<=base+ideal
            shared=groups[k+'shared']['methods']
            checks[k+'copy']=shared[MAIN]['all']['cost']<=shared['last']['all']['cost']
            for d in ('independent','shared'):
                checks[k+'stable/'+d]=(rows[k+d]['shift'][MAIN]<1e-12 and
                    rows[k+d]['acts'][MAIN]==rows[f'{seed}/0/{d}']['acts'][MAIN])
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
