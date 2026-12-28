"""Compare matched observations against different latent outcomes, without hidden labels in the learner."""
from pathlib import Path
import sys
import time
from train import ROOT,read,save,digest,SEEDS,MODELS,METHODS,MAIN,PATHS,np
from probe import sequence


def choices(values):
    a=values[:,5:]
    b=values[:,4:-1]
    c=values[:,3:-2]
    return dict(last=a,vote=((a+b+c)>=2).astype(int),agree=np.where((a==b)&(a==c),a,-1))


def evaluate(fit,root=ROOT/'results'):
    out={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))['rows']
        for width,t in fit.items():
            for mode in ('random','near'):
                history={}
                for path in PATHS:
                    probs=data[f'{width}/{mode}/{path}']
                    predictions=choices(sequence(t,path))
                    for m in MODELS:
                        x=np.array(probs[m])[:,5:]
                        predictions[m]=np.where(x>=.8,1,np.where(x<=.2,0,-1))
                    history[path]=predictions
                for m in METHODS:
                    blocks=[]
                    for path in PATHS:
                        truth=sequence(t,'change' if path=='change' else 'steady')[:,5:]
                        actions=history[path][m]
                        change=actions!=history['steady'][m]
                        blocks.append(np.stack([truth,actions,change],axis=-1))
                    out[f'{seed}/{width}/{mode}/{m}']=np.stack(blocks).tolist()
    return out


def summarize(events):
    a=events.reshape(-1,3)
    y,x,shift=a.T
    bad=int(((x>=0)&(x!=y)).sum())
    skip=int((x<0).sum())
    return dict(total=len(a),correct=len(a)-skip-bad,wrong=bad,defer=skip,cost=4*bad+skip,shift=int(shift.sum()))


def metric(a,t):
    q=np.array(t['target'])
    n=a.shape[3]
    mask=np.arange(n)!=q[:,None]
    focal=np.stack([path[np.arange(32),:,q] for path in a])
    others=a[:2].transpose(1,3,0,2,4)[mask]
    neighbor=a[:2].transpose(1,3,0,2,4)[np.arange(32),(q+1)%n]
    views=dict(amb=focal[:2,:,:2],change=focal[0,:,2:],burst=focal[1,:,2:],
               others=others,neighbor=neighbor,stable=a[2],both=a[:2])
    result={name:summarize(v) for name,v in views.items()}
    result['prefix']=bool(np.array_equal(a[0,:,:2,:,1],a[1,:,:2,:,1]))
    result['byRound']={k:[summarize(focal[i,:,j]) for j in range(7)] for i,k in enumerate(PATHS[:2])}
    return result


def score(rows,fit):
    groups={}
    checks={}
    for seed in map(str,SEEDS):
        for width,t in fit.items():
            for mode in ('random','near'):
                name=f'{seed}/{width}/{mode}'
                g={m:metric(np.array(rows[name+'/'+m]),t) for m in METHODS}
                groups[name]=g
                z=g[MAIN]
                checks[name+'/prefix']=all(v['prefix'] for v in g.values())
                checks[name+'/amb']=10*z['amb']['defer']>=9*z['amb']['total']
                for k in ('change','burst'):
                    checks[name+'/'+k]=10*z[k]['correct']>=9*z[k]['total']
                for k in ('others','neighbor','stable'):
                    checks[name+'/'+k]=100*z[k]['wrong']<=z[k]['total'] and 20*z[k]['correct']>=19*z[k]['total']
                checks[name+'/cost']=z['both']['cost']<=g['agree']['both']['cost']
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
