"""Post hoc one-step interventions on identical histories and identical next inspections."""
import gzip, json, math, sys
from pathlib import Path
import numpy as np


def compare(folder):
    def load(name):
        return json.loads(gzip.decompress((folder/(name+'.json.gz')).read_bytes()))
    params=load('fit')['models']['full']['weights']
    events=load('events')
    a,b,c,d,e,f,u,v,g,k=params
    sigmoid=lambda h:1/(1+math.exp(-u*h-v))
    result={}
    assert len(events)==128
    indices=np.random.default_rng(118600).integers(0,128,(5000,128))
    for arm in ('stable','swap','partial','return','flat'):
        observations=[]
        for seed,world in events.items():
            if any((p/'STOP').exists() for p in (folder,Path(__file__).parent)):
                raise SystemExit('STOP')
            info=world[arm]
            trace=info['traces']['full_choose']
            rows=info['rows']
            h=[0.]*4
            indiv=[]
            for t in range(15):
                j,_,y,*probs=trace[t]
                source=rows[t][0][j]
                assert y==rows[t][2][j]
                p=sigmoid(h[source])
                assert abs(p-probs[j])<1e-12
                def peer(z,label):
                    err=(p-label)**2-.25
                    return math.tanh((d+g*err)*z+(e+k*err)*(2*label-1)+f)
                nextj=trace[t+1][0]
                target=rows[t+1][0][1-nextj]
                old=h[target]
                truth=rows[t+1][2][1-nextj]
                h=[math.tanh(a*z+b*(2*y-1)+c) if i==source else peer(z,y) for i,z in enumerate(h)]
                observed=sigmoid(h[target])
                assert abs(observed-trace[t+1][3+1-nextj])<1e-12
                if target==source:
                    indiv.append(None)
                    continue
                neutral=sigmoid(p*peer(old,1)+(1-p)*peer(old,0))
                opposite=sigmoid(peer(old,1-y))
                actual=int(observed>.25)
                muted=int(neutral>.25)
                assert actual==trace[t+1][1]
                cost=lambda bit:.25 if bit else truth
                indiv.append([int((p-y)**2>.25),actual,muted,truth,int((opposite>.25)!=bool(actual)),
                              cost(actual)-cost(muted),(observed-truth)**2-(neutral-truth)**2])
            observations.append(indiv)
        stats={}
        for window,start,end in [('all',1,16),('late',8,16),('recovery',11,16)]:
            for category in ('all','expected','unexpected'):
                diffs=[];rows=[];ignored=0
                for subj in observations:
                    sub=[]
                    for entry in subj[start-1:end-1]:
                        if entry is None:
                            ignored+=1
                        elif category=='all' or entry[0]==int(category=='unexpected'):
                            sub.append(entry)
                    rows.extend(sub)
                    diffs.append(sum(x[5] for x in sub))
                paired=np.array(diffs)
                stats[window+'_'+category]=dict(n=len(rows),same_source=ignored,
                    added_pause=sum(x[1]>x[2] for x in rows),removed_pause=sum(x[1]<x[2] for x in rows),
                    improved=sum(x[5]<0 for x in rows),harmed=sum(x[5]>0 for x in rows),
                    opposite_changed=sum(x[4] for x in rows),
                    brier_change=sum(x[6] for x in rows)/max(len(rows),1),cost_delta=sum(diffs),
                    ci=np.quantile(paired[indices].mean(1),[.025,.975]).tolist(),per_world=diffs)
            all_rows=stats[window+'_all']
            assert all_rows['n']+all_rows['same_source']==128*(end-start)
            assert all_rows['added_pause']+all_rows['removed_pause']==all_rows['improved']+all_rows['harmed']
        result[arm]=stats
    return result


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    root=Path(sys.argv[1])
    report=compare(root)
    path=root/'onestep.json'
    if path.exists():assert json.loads(path.read_bytes())==report
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            json.dump(report,f,indent=2,allow_nan=False,sort_keys=True)
            f.write('\n')
    for arm,items in report.items():
        print(arm,{name:x['cost_delta'] for name,x in items.items()})
