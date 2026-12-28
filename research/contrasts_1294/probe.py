"""Use the selected feedback address to drive live content writes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from contrasts_1294.train import votes,ask,decide,read,save
from livewrite_1285.probe import inspect,write,ARMS as BATCH
from response_1267.probe import Reader,check,net,stamp,reset,np,fingerprint
from cycle_1268.stream import layout


def teacher(domain,case,world,q):
    return votes(domain,case['pool'][q])[world]


def simulate(model,items,turn,domain,cases):
    state=net.start(model.p,len(BATCH))
    assert len(BATCH)==8
    steps=[]
    questions=[[] for _ in BATCH]
    last=[[] for _ in BATCH]
    try:
        for i in range(18):
            check()
            choices=[]
            values=[]
            queries=[]
            for j in range(8):
                case=cases[j//4]
                q=None
                if i<4:
                    k=i
                    v=(i+2)%4
                else:
                    hist=list(zip(questions[j],last[j]))
                    assert all(bit in (0,1) for _,bit in hist)
                    if i<6:
                        q=ask(domain,case,hist)
                        k=v=None
                        if q is not None:
                            k=i-4
                            questions[j].append(q)
                            v=teacher(domain,case,j%4,q)
                    else:
                        bit=decide(domain,case,hist,case['test'][i-6])
                        k=None if bit is None else 2+(turn^bit)
                        v=(i+turn)%4
                choices.append(k)
                values.append(v)
                queries.append(q)
            before=[stamp(state,j) for j in range(8)]
            stats=[None]*8
            for value in sorted(set(values)-{None}):
                active=[k if v==value else None for k,v in zip(choices,values)]
                evidence=write(model,state,items,active,value,min(i+1,4),i<4)
                for j,k in enumerate(active):
                    if k is not None:
                        stats[j]=evidence[j]
            after=[stamp(state,j) for j in range(8)]
            assert all(before[j]==after[j] for j,k in enumerate(choices) if k is None)
            readings=inspect(model,state,items)
            last=[np.asarray(r['score']).sum(1).argmax(1).tolist() for r in readings]
            steps.append(dict(values=values,queries=queries,destinations=choices,
                              before=before,after=after,stats=stats,reads=readings))
    finally:
        reset(state)
    assert all(not v.any() for v in state.values())
    return dict(steps=steps)


def run(dest,base,gate,seed,trained,fit):
    check()
    model=Reader(base,gate,seed,'cue',trained)
    items=[layout(0)[2],layout(1)[6],layout(0)[7],layout(1)[2]]
    initial=fingerprint(model.p)
    groups=[]
    for n in (0,1):
        groups.append(simulate(model,items,int(seed==283000),n,fit[2*n:2*n+2]))
        model.check()
        assert fingerprint(model.p)==initial
    save(dest,str(seed)+'.json.gz',dict(seed=seed,groups=groups,items=items,
                    weights=initial,projection=model.projection,extra=model.extra))
    print('Checked two tasks on independent fast states.',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,base,gate,seed,trained,fit=sys.argv[1:]
    run(Path(dest),Path(base),Path(gate),int(seed),Path(trained),read(Path(fit)))
