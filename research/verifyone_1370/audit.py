"""Reconstruct every direct or relational answer by filtering the full assignment set."""
from pathlib import Path
from itertools import product
from collections import Counter
import sys
import numpy as np
from train import ROOT,read
from askrepair_1369.audit import available,status,compute,scenes,inspect,readout
NAMES=['none','pair','single','random','mixed','balance','all']


def audit(root):
    panels=dict(six=[5761706,6,9,128],eight=[5761708,8,12,128],twelve=[5761712,12,18,128],
                live=[6761700,6,9,8],old6=[5761696,6,9,128],old8=[5761698,8,12,128],old12=[5761702,12,18,128])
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
            oldset=name.startswith('old')
            modes=['none','pair','all'] if oldset else NAMES
            n=args[1]
            bits=np.array(list(product([False,True],repeat=n)))
            label=key+'/'+name
            totals={m:Counter() for m in modes}
            reads=faults=0
            assert len(rows[label])==len(data['panels'][name])==args[3]
            for j,(old,now,bad,obs) in enumerate(scenes(*args)):
                truth=[x if i in bad else now[i] for i,x in enumerate(old)]
                if name=='live':
                    assert readout(data['first'][-1],j)==old and readout(data['edits'][-1],j)==now
                world,order=available(old,now,obs,args[0]+10000+j,bits)
                positions=np.random.default_rng(args[0]+20000+j).permutation(n).tolist()
                orig=status(world,old,now)[0]
                def outcome(v,a,b):
                    return v[a]==(now[a] if b<0 else v[b])
                def broken(positions,history):
                    v=[x if i in positions else now[i] for i,x in enumerate(old)]
                    return int(any(outcome(v,a,b)!=y for a,b,y in history))
                result={}
                observed=data['panels'][name][j]
                if oldset:
                    tag={'old6':'six','old8':'eight','old12':'twelve'}[name]
                    assert observed['pair']==prior['panels'][tag][j]['learn']
                assert set(observed)==set(modes)
                for m in modes:
                    remain=order[:]
                    feasible=world
                    empty=0
                    extra=[]
                    while True:
                        undo,hold=status(feasible,old,now)
                        direct=[(x,-1) for x in positions if x not in undo+hold]
                        if m=='none' or (m!='all' and (len(extra)==3 or len(feasible)==1)):
                            break
                        menu=[]
                        if m in ['all','pair','mixed','balance']:
                            menu.extend(remain)
                        if m in ['single','random','mixed','balance']:
                            menu.extend(direct)
                        if not menu:
                            break
                        if m in ['all','random']:
                            a,b=menu[0]
                        elif m=='balance':
                            def split(item):
                                x,y=item
                                pos=int(np.sum(feasible[:,x]==(now[x] if y==-1 else feasible[:,y])))
                                return min(pos,len(feasible)-pos)
                            a,b=max(menu,key=split)
                        else:
                            history=obs+[r for r in extra if r[1]>=0]
                            pairs=[q for q in menu if q[1]>=0]
                            xx=compute(old,now,history,undo,hold,pairs).tolist() if pairs else []
                            for q,y in menu:
                                if y==-1:
                                    degree=sum(q in (x,z) for x,z,_ in history)
                                    clashes=sum(broken(undo,[(x,z,v)]) for x,z,v in history if q in (x,z))
                                    xx.append([0,0,degree/4,clashes/2,0,1,0,0,1,1,0,0,.5,1,.25,.25])
                            scores=np.rint(1e6*predict(xx))
                            a,b=menu[max(range(len(menu)),key=lambda k:scores[k])]
                        if b!=-1:
                            remain.remove((a,b))
                        y=int(outcome(truth,a,b))
                        extra.append([a,b,y])
                        active=(feasible[:,a]==(feasible[:,b] if b>=0 else now[a]))==y
                        empty+=int(active.all())
                        feasible=feasible[active]
                    assert observed[m]==dict(undo=undo,hold=hold,questions=extra)
                    dc=sum(b==-1 for a,b,y in extra)
                    result[m]=dict(asked=len(extra),empty=empty,complete=int(sorted(bad)==undo),
                               direct=dc,weighted=len(extra)+dc,ambiguous=int(len(feasible)!=1),
                               unresolved=sum(len(set(col))>1 for col in feasible.T),
                               missing=sum(q not in undo for q in bad),wrong=sum(q not in bad for q in undo),
                               gain=sum(q in bad and q not in orig for q in undo),
                               conflict=broken(undo,obs+extra),prior=broken(undo,obs),added=broken(undo,extra),
                               possible=len(feasible))
                    totals[m].update(result[m])
                count,err,end=inspect(data,j,old,now,observed['mixed']['undo']) if name=='live' else (0,0,None)
                assert rows[label][j]==dict(methods=result,initial=broken(orig,obs),faults=err,checks=count,final=end)
                faults+=err
                reads+=count
            groups[label]=dict(methods=totals,reads=reads,faults=faults)
            if oldset:
                continue
            x=totals['mixed']
            checks[label+'/wrong']=x['wrong']==0
            if name=='live':
                checks[label+'/live']=faults==0 and x['gain']>0 and x['direct']>0
            else:
                p=totals['pair']
                checks[label+'/pair']=x['missing']<p['missing'] and x['complete']>p['complete'] and x['conflict']<=p['conflict']
                checks[label+'/cost']=totals['single']['direct']>x['direct']
                checks[label+'/single']=all(totals[m]['complete']<=x['complete'] for m in ['single','random'])
                checks[label+'/balance']=20*x['complete']>=19*totals['balance']['complete']
    assert set(rows)==set(groups)
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified all pair ceilings, direct queries and frozen scores.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
