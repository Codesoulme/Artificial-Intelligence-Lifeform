"""Use the selected feedback address to drive live content writes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from locality_1293.train import CELLS,METHODS,read,save
from causal_1291.stream import refit,predict
from livewrite_1285.probe import inspect,write,ARMS as BATCH
from response_1267.probe import Reader,check,net,stamp,reset,np,fingerprint
from cycle_1268.stream import layout


def decide(asked,row,bits):
    # The fitted coefficients are local to this one decision.
    if bits:
        for example,bit in zip(asked,bits):
            if row['span']==example['span'] and row['stem']==example['stem']:
                return 2+row['options'][bit]
    weights=refit(asked,bits)
    sign=predict(weights,row['span'],row['stem'],False)
    return 2+row['options'][int(sign>0)]


def simulate(model,items,turn,case,cells):
    state=net.start(model.p,len(BATCH))
    assert len(cells)==len(BATCH)
    steps=[]
    last=[[] for _ in cells]
    try:
        for i in range(40):
            check()
            choices=[]
            values=[]
            answers=[]
            variants=[]
            for j,(start,lesson) in enumerate(cells):
                task=case[j//4]
                reply=None
                routes=None
                if i<4:
                    k=i
                    v=start[i] if i<2 else (i+turn)%4
                elif i<6:
                    k=i-4
                    options=task['asked'][k]['options']
                    reply=options[lesson[k]]
                    v=options.index(reply)
                else:
                    row=task['rows'][i-6]
                    pair=task['pairs'][i-6]
                    x,y=last[j][:2]
                    assert x in (0,1) and y in (0,1)
                    base=decide(task['asked'],row,()) if j<4 else 2+row['options'][row['span'].count('→')%2]
                    def use(idx,bits):
                        return base if idx is None else 2+row['options'][bits[idx]]
                    key=pair['learned']
                    k=use(key,(x,y))
                    routes={'live':k,'table':use(key,lesson),'frozen':base,
                            'cosine':use(pair['simple'],(x,y)),
                            'global':decide(task['asked'],row,(x,y)),
                            'flipA':use(key,(1-x,y)),'flipB':use(key,(x,1-y))}
                    v=([1,3,2,0,3,1,2,1,0,3][(i-6)%10]+turn)%4
                choices.append(k)
                values.append(v)
                answers.append(reply)
                variants.append(routes)
            before=[stamp(state,j) for j in range(len(cells))]
            stats=[None]*len(cells)
            for value in sorted(set(values)):
                active=[k if v==value else None for k,v in zip(choices,values)]
                evidence=write(model,state,items,active,value,min(i+1,4),i<4)
                for j,k in enumerate(active):
                    if k is not None:
                        stats[j]=evidence[j]
            after=[stamp(state,j) for j in range(len(cells))]
            readings=inspect(model,state,items)
            last=[np.asarray(r['score']).sum(1).argmax(1).tolist() for r in readings]
            steps.append(dict(values=values,answers=answers,destinations=choices,variants=variants,
                              before=before,after=after,stats=stats,reads=readings))
    finally:
        reset(state)
    assert all(not v.any() for v in state.values())
    return dict(cells=list(cells),steps=steps)


def run(dest,base,gate,seed,trained,fit):
    check()
    model=Reader(base,gate,seed,'cue',trained)
    items=[layout(0)[2],layout(1)[6],layout(0)[7],layout(1)[2]]
    initial=fingerprint(model.p)
    groups=[]
    for n in (0,):
        groups.append(simulate(model,items,int(seed==283000),fit[str(seed)],CELLS[n:n+8]))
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
