"""Only questions are kept outside fast weights. Corrections touch one answer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from retraction_1308.train import prior,read,save,teacher,universe,filter_history,select,recall
from livewrite_1285.probe import inspect,write,ARMS as BATCH
from response_1267.probe import Reader,check,net,stamp,reset,np,fingerprint
from cycle_1268.stream import layout


def simulate(model,items,fit,records):
    state=net.start(model.p,len(BATCH))
    assert len(BATCH)==8
    steps=[]
    last=[]
    asked=[[None]*12 for _ in BATCH]
    tasks=[universe(t,r['mass']) for t,r in zip(fit,records,strict=True)]
    teachers=[teacher(t)[0] for t in fit]
    try:
        for i in range(25):
            check()
            choices=[None]*8
            values=[None]*8
            if i<12:
                choices=[i]*8
                values=[2]*8
            else:
                for j in range(8):
                    if i>=20 and j%2:
                        continue
                    if i==20:
                        choices[j]=0
                        values[j]=teachers[j//2][asked[j][0]]
                        continue
                    bank=tasks[j//2][0]
                    live,_=filter_history(bank,asked[j],last[j])
                    addr=select(bank,live)
                    if addr is not None:
                        pos=i-12-int(i>20)
                        asked[j][pos]=addr
                        choices[j]=pos
                        values[j]=teachers[j//2][addr]^int(j%2==0 and i==12)
            before=[stamp(state,j) for j in range(8)]
            stats=[None]*8
            for value in sorted(set(values)-{None}):
                active=[k if v==value else None for k,v in zip(choices,values)]
                evidence=write(model,state,items,active,value,min(i+1,12),i<12)
                for j,k in enumerate(active):
                    if k is not None:
                        stats[j]=evidence[j]
            after=[stamp(state,j) for j in range(8)]
            assert all(before[j]==after[j] for j,k in enumerate(choices) if k is None)
            readings=inspect(model,state,items)
            last=[np.asarray(r['score']).sum(1).argmax(1).tolist() for r in readings]
            snapshot=[]
            if i>=19:
                for j in range(8):
                    bank,test=tasks[j//2]
                    live,_=filter_history(bank,asked[j],last[j])
                    snapshot.append(dict(live=live.tolist(),now=recall(test,live)))
            steps.append(dict(values=values,destinations=choices,before=before,after=after,
                              stats=stats,reads=readings,asked=[x.copy() for x in asked],snapshot=snapshot))
    finally:
        reset(state)
    assert all(not v.any() for v in state.values())
    return steps


def run(dest,base,gate,seed,trained,fit):
    check()
    model=Reader(base,gate,seed,'cue',trained)
    slots=(layout(0)+layout(1))[:12]
    items=slots if seed==282000 else slots[::-1]
    assert len(set(map(tuple,items)))==12
    initial=fingerprint(model.p)
    records=prior(str(seed)+'.json.gz')['rows']['14'][:4]
    steps=simulate(model,items,fit,records)
    model.check()
    assert fingerprint(model.p)==initial
    save(dest,str(seed)+'.json.gz',dict(seed=seed,steps=steps,items=items,
                    weights=initial,projection=model.projection,extra=model.extra))
    print('Live answer corrections checked',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,base,gate,seed,trained,fit=sys.argv[1:]
    run(Path(dest),Path(base),Path(gate),int(seed),Path(trained),read(Path(fit)))
