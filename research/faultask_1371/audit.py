"""Check feedback counts from all assignments separately from the streaming masks."""
from pathlib import Path
from itertools import product,combinations
from collections import Counter
import sys
import numpy as np
from train import ROOT,read
from askrepair_1369.audit import status,compute,scenes,inspect,readout
NAMES=['none','strict','network','direct','weight','hybrid']


def audit(root):
    panels={}
    for label,n,k in [('six',6,9),('eight',8,12),('twelve',12,18)]:
        for c in ('clean','early','late','double'):
            panels[label+'_'+c]=[5861700+n,n,k,96]
    panels['live']=[6861700,6,9,8]
    assert read(root/'fit.json')==dict(panels=panels)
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
        prior=read(ROOT.parent/'askrepair_1369/results'/(key+'.json.gz'))
        assert weights==prior['nets']
        for name,args in panels.items():
            n=args[1]
            bits=np.array(list(product([False,True],repeat=n)))
            label=key+'/'+name
            totals={m:Counter() for m in NAMES}
            reads=faults=0
            assert len(rows[label])==len(data['panels'][name])==args[3]
            for j,(old,now,bad,obs) in enumerate(scenes(*args)):
                truth=[x if i in bad else now[i] for i,x in enumerate(old)]
                if name=='live':
                    assert readout(data['first'][-1],j)==old and readout(data['edits'][-1],j)==now
                    kind=['early','late'][j%2]
                else:
                    kind=name.split('_')[1]
                random_seed=args[0]+j
                answers=[list(q) for q in obs]
                if kind=='early':
                    z=int(np.random.default_rng(random_seed+30000).integers(len(obs)))
                    answers[z][-1]=1-answers[z][-1]
                order=list(combinations(range(n),2))
                np.random.default_rng(random_seed+10000).shuffle(order)
                order.extend((int(p),-1) for p in np.random.default_rng(random_seed+20000).permutation(n))
                world=np.where(bits,np.array(old),np.array(now))
                initial=sum((world[:,a]==world[:,b])!=y for a,b,y in answers)
                v=world[initial<=1]
                misses=initial[initial<=1]
                matrix=np.array([v[:,a]==(now[a] if b<0 else v[:,b]) for a,b in order])
                observed=data['panels'][name][j]
                assert set(observed)==set(NAMES)
                result={}
                for m in NAMES:
                    extra=[]
                    loss=misses.copy()
                    while True:
                        valid=loss<=int(m!='strict')
                        live=v[valid]
                        zero=int((loss==0).sum())
                        once=len(live)-zero
                        undo,hold=status(live,old,now) if len(live) else ([],[])
                        if len(live)<2 or len(extra)==3 or m=='none':
                            break
                        current=matrix[:,valid]
                        menu=[int(i) for i in np.flatnonzero(current.any(1)&~current.all(1))
                              if m!='direct' or order[i][1]<0]
                        assert menu
                        if m in ('hybrid','weight','direct'):
                            after=loss[valid]
                            def worst(i):
                                def size(y):
                                    post=after+(current[i]!=y)
                                    return int((post==0).sum())*(3-len(extra))+int((post==1).sum())
                                return max(size(0),size(1))
                            scores=[worst(i) for i in menu]
                            best=min(scores)
                            menu=[i for i,s in zip(menu,scores) if s==best]
                        pos=0
                        if m in ('network','hybrid','strict') and len(menu)>1:
                            history=answers+[q for q in extra if q[1]>=0]
                            pairs=[order[i] for i in menu if order[i][1]>=0]
                            xx=compute(old,now,history,undo,hold,pairs).tolist() if pairs else []
                            active=[x if i in undo else now[i] for i,x in enumerate(old)]
                            for i in menu:
                                q,y=order[i]
                                if y==-1:
                                    degree=sum(q in (x,z) for x,z,_ in history)
                                    clashes=sum((active[x]==active[z])!=w0 for x,z,w0 in history if q in (x,z))
                                    xx.append([0,0,degree/4,clashes/2,0,1,0,0,1,1,0,0,.5,1,.25,.25])
                            scores=np.rint(1e6*predict(xx))
                            pos=max(range(len(scores)),key=lambda i:scores[i])
                        ix=menu[pos]
                        a,b=order[ix]
                        y=int(truth[a]==(truth[b] if b!=-1 else now[a]))
                        if (kind=='late' and not extra) or (kind=='double' and len(extra)<2):
                            y=1-y
                        extra.append([a,b,y])
                        loss+=matrix[ix]!=y
                    assert observed[m]==dict(undo=undo,hold=hold,questions=extra,exact=zero,once=once)
                    if m=='none':
                        orig=undo
                    direct=sum(b==-1 for a,b,y in extra)
                    seen=set((a,b) for a,b,y in answers)
                    repeats=0
                    for a,b,y in extra:
                        repeats+=int((a,b) in seen)
                        seen.add((a,b))
                    result[m]=dict(asked=len(extra),complete=int(sorted(bad)==undo),repeat=repeats,
                             rejected=int(not len(live)),ambiguous=int(len(live)>1),direct=direct,weighted=len(extra)+direct,
                             missing=sum(q not in undo for q in bad),wrong=sum(q not in bad for q in undo),
                             gain=sum(q in bad and q not in orig for q in undo),
                             differs=int(extra!=observed['weight']['questions']))
                    totals[m].update(result[m])
                count,err,end=inspect(data,j,old,now,observed['hybrid']['undo']) if name=='live' else (0,0,None)
                assert rows[label][j]==dict(methods=result,faults=err,checks=count,final=end)
                faults+=err
                reads+=count
            groups[label]=dict(methods=totals,reads=reads,faults=faults)
            x=totals['hybrid']
            checks[label+'/safe']=x['wrong']==0
            if name=='live':
                checks[label+'/live']=faults==x['rejected']==0 and x['gain']>0
            elif kind!='double':
                checks[label+'/available']=x['rejected']==0
                checks[label+'/none']=x['missing']<totals['none']['missing'] and x['complete']>totals['none']['complete']
                checks[label+'/other']=all(totals[m]['complete']<=x['complete'] for m in ['network','direct'])
        def aggregate(m,conditions):
            return sum((groups[key+'/'+prefix+'_'+c]['methods'][m] for prefix in ['six','eight','twelve']
                        for c in conditions),Counter())
        x,y=[aggregate(m,['clean','early','late']) for m in ['hybrid','weight']]
        checks[key+'/learn']=x['complete']>y['complete'] and x['missing']<y['missing'] and x['direct']<=y['direct']
        checks[key+'/strict']=aggregate('hybrid',['early','late'])['wrong']<aggregate('strict',['early','late'])['wrong']
    assert set(rows)==set(groups)
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified exact discrepancy counts and every learned tie break.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
