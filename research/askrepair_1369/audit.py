"""Verify the adaptive policy with explicit sets of compatible assignments."""
from pathlib import Path
from collections import Counter
from itertools import product
import sys
import numpy as np
from train import ROOT,read
from multiedit_1368.audit import scenes,inspect,readout
NAMES=['none','random','conflict','independent','balance','learn']


def available(old,now,obs,seed,choices):
    n=len(old)
    universe=np.where(choices,np.array(old),np.array(now))
    used={(a,b) for a,b,_ in obs}
    pairs=[(a,b) for a in range(n) for b in range(a+1,n) if (a,b) not in used]
    rng=np.random.default_rng(seed)
    rng.shuffle(pairs)
    for a,b,y in obs:
        universe=universe[(universe[:,a]==universe[:,b])==y]
    return universe,pairs


def status(v,old,now):
    assert len(v)
    return ([j for j,x in enumerate(old) if (v[:,j]==x).all()],
            [j for j,x in enumerate(now) if (v[:,j]==x).all()])


def compute(old,now,obs,undo,hold,pairs):
    active=[x if j in undo else now[j] for j,x in enumerate(old)]
    counts=Counter(i for a,b,_ in obs for i in [a,b])
    conflicts=Counter(i for a,b,y in obs if (active[a]==active[b])!=y for i in [a,b])
    rows=[]
    for a,b in pairs:
        features=[]
        endpoints=[]
        for j in (a,b):
            features.extend([j in undo,j in hold,.25*counts[j],.5*conflicts[j]])
            endpoints.append([active[j]] if j in undo+hold else [now[j],old[j]])
        features.extend(x==y for x in [now[a],old[a]] for y in [now[b],old[b]])
        relation=[x==y for x in endpoints[0] for y in endpoints[1]]
        p=sum(relation)/len(relation)
        k=sum(len(v)-1 for v in endpoints)
        rows.append(features+[p,k,p-p*p,k*(p-p*p)])
    return np.array(rows,float)


def train_check(net,u,predict):
    bits=np.array(list(product([False,True],repeat=6)))
    xs=[]
    targets=[]
    for i,(old,now,bad,obs) in enumerate(scenes(u,6,7,1536)):
        universe,order=available(old,now,obs,u+10000+i,bits)
        undo,hold=status(universe,old,now)
        xs.append(compute(old,now,obs,undo,hold,order[:1])[0])
        a,b=order[0]
        actual=[x if j in bad else now[j] for j,x in enumerate(old)]
        y=actual[a]==actual[b]
        left,right=status(universe[(universe[:,a]==universe[:,b])==y],old,now)
        targets.append(len(set(left+right)-set(undo+hold)))
    assert net['targets']==targets
    assert abs(float(np.mean((predict(xs)-targets)**2))-net['final'])<1e-9


def audit(root):
    panels=dict(six=[5761696,6,9,128],eight=[5761698,8,12,128],twelve=[5761702,12,18,128],live=[6761690,6,9,8])
    assert read(root/'fit.json')==dict(panels=panels,count=1536,seeds=[3761690,4761690],steps=1200)
    rows=read(root/'decisions.json.gz')
    slots=[[[18,26,34],[18,26,35],[19,26,34],[17,26,34],[16,26,34],[18,24,35],[18,27,35],[18,25,35]],
           [[19,24,34],[19,24,35],[16,24,34],[18,24,34],[17,24,34],[19,26,35],[19,25,35],[19,27,35]]]
    groups={}
    checks={}
    for turn,key in enumerate(('282000','283000')):
        data=read(root/(key+'.json.gz'))
        assert data['items']==slots[turn][::1-2*turn] and data['seed']==int(key)
        weights=data['nets']
        w,bias,t,d=map(np.asarray,weights['weights'])
        def predict(x):
            return np.tanh(np.asarray(x)@w+bias)@t+d[0]
        table=read(ROOT.parent/'multiedit_1368/results'/(key+'.json.gz'))['nets']['prob']
        assert all((x>=.5)==(i//4==i%4) for i,x in enumerate(table))
        train_check(weights,3761690+turn*1000000,predict)
        for name,args in panels.items():
            label=key+'/'+name
            n=args[1]
            bits=np.array(list(product([False,True],repeat=n)))
            groups[label]=g={q:dict(count=0,methods={}) for q in ('all','initial','quiet')}
            g.update(faults=0,reads=0)
            assert len(rows[label])==len(data['panels'][name])==args[3]
            for j,(old,now,bad,obs) in enumerate(scenes(*args)):
                truth=[x if i in bad else now[i] for i,x in enumerate(old)]
                if name=='live':
                    assert readout(data['first'][-1],j)==old and readout(data['edits'][-1],j)==now
                universe,order=available(old,now,obs,args[0]+10000+j,bits)
                orig=status(universe,old,now)[0]
                def broken(positions,history):
                    v=[x if i in positions else now[i] for i,x in enumerate(old)]
                    return int(any(int(v[a]==v[b])!=y for a,b,y in history))
                initial=broken(orig,obs)
                result={}
                observed=data['panels'][name][j]
                for m in NAMES:
                    remain=order[:]
                    feasible=universe
                    empty=0
                    extra=[]
                    for i in range(4):
                        undo,hold=status(feasible,old,now)
                        if m=='none' or i==3 or len(feasible)==1 or not remain:
                            break
                        if m=='random':
                            pos=0
                        elif m=='balance':
                            sizes=[int((feasible[:,a]==feasible[:,b]).sum()) for a,b in remain]
                            pos=max(range(len(sizes)),key=lambda z:min(sizes[z],len(feasible)-sizes[z]))
                        else:
                            xx=compute(old,now,obs+extra,undo,hold,remain)
                            if m=='learn':
                                scores=np.rint(1e6*predict(xx))
                            elif m=='independent':
                                scores=-np.abs(.5-xx[:,12])
                            else:
                                scores=xx[:,3]+xx[:,7]
                            pos=int(np.argmax(scores))
                        a,b=remain.pop(pos)
                        y=int(truth[a]==truth[b])
                        extra.append([a,b,y])
                        active=(feasible[:,a]==feasible[:,b])==y
                        empty+=int(active.all())
                        feasible=feasible[active]
                    assert observed[m]==dict(undo=undo,hold=hold,questions=extra)
                    result[m]=dict(asked=len(extra),empty=empty,complete=int(sorted(bad)==undo),
                               missing=sum(q not in undo for q in bad),wrong=sum(q not in bad for q in undo),
                               gain=sum(q in bad and q not in orig for q in undo),
                               conflict=broken(undo,obs+extra),prior=broken(undo,obs),added=broken(undo,extra),
                               possible=len(feasible))
                count,faults,final=inspect(data,j,old,now,observed['learn']['undo']) if name=='live' else (0,0,None)
                assert rows[label][j]==dict(methods=result,initial=initial,faults=faults,checks=count,final=final)
                g['reads']+=count
                g['faults']+=faults
                for q in ['all','initial' if initial else 'quiet']:
                    g[q]['count']+=1
                    for m,v in result.items():
                        g[q]['methods'].setdefault(m,Counter()).update(v)
            for q in ['initial','quiet']:
                if not g[q]['count']:
                    g[q]['methods']={m:{k:0 for k in result[m]} for m in NAMES}
            scores=g['all']['methods']
            learned=scores['learn']
            checks[label+'/wrong']=learned['wrong']==0
            if name=='live':
                checks[label+'/live']=g['faults']==0 and learned['gain']>=1
            else:
                for m in ['none','random']:
                    checks[label+'/'+m]=all(learned[k]<scores[m][k] for k in ['missing','conflict']) and learned['complete']>scores[m]['complete']
                for m in ['conflict','independent']:
                    checks[label+'/'+m]=scores[m]['complete']<=learned['complete']
                checks[label+'/balance']=20*learned['complete']>=19*scores['balance']['complete']
    assert set(rows)==set(groups)
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified training gains, adaptive questions and live actions.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
