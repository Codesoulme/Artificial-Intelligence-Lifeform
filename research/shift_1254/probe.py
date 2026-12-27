"""T1254: locked T1253 protection on new paired nine-step streams."""
import sys, random, gzip, json
from itertools import permutations
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from successive_1250.probe import (Reader,guard,curriculum as pairs50,prior,cli,net,stamp,reset,
    old31,old34,prior_pairs,pairs45,pairs48,np,fingerprint,rank,remove,inspect,SITES)


from shield_1253.probe import protect


def curriculum():
    a=list(permutations(range(4),3));b=a.copy();rng=random.Random(125400)
    excluded=[dict(old31()),dict(old34())]+[{r[:3]:r[3:] for r in fn()} for fn in (prior_pairs,pairs45,pairs48,pairs50)]
    for _ in range(100000):
        rng.shuffle(b)
        if all(y not in (x,tuple((v+1)%4 for v in x),*(d[x] for d in excluded)) for x,y in zip(a,b)):
            return [x+y for x,y in zip(a,b)]
    raise AssertionError('no pairing')


def schedule(n,cue):
    indices=[]; count=[0,0]
    for letter in ('XXXYYY','XYYXXY','XYXXYY')[n//8]:
        side=(cue+(letter=='Y'))%2
        indices.append(3*side+count[side]);count[side]+=1
    side=n%2;pos=(n//2+1)%3
    return indices+[3*side+pos,3*(1-side)+(pos+2)%3,3*side+(pos+1)%3]


def feedback(n,slot,step,rule,cue):
    if step<6 and slot==schedule(n,cue)[6]:
        return rule[(slot//3)*3+(slot+2-(n//8)%2)%3]
    if step>=7:
        # Synthetic environment changes a taught value. The new observation
        # equals the formerly absent class. The new target is never supplied.
        start=3*(slot//3)
        return next(v for v in range(4) if v not in rule[start:start+3])
    return rule[slot]


def run(dest,base,gate,seed,arm,trained,cue,mode):
    guard(); model=Reader(base,gate,seed,arm,trained)
    items=[[a,26,34] for a in (19,17,18)]+[[16,a,35] for a in (24,27,25)]
    questions=[[16,26,34],[16,26,35]]+items+list(prior.OLD)
    rules=curriculum(); rows=[]
    for start in (0,8,16):
        state=net.start(model.p,8); batch=[dict(initial=stamp(state,i),steps=[]) for i in range(8)]
        personal=sum(v.nbytes for v in state.values())//8
        history=np.empty((8,6 if mode=='shield' else 0,3),dtype=np.int16)
        try:
            for step in range(9):
                guard()
                if any((d/'STOP').exists() for d in (HERE,HERE/'results',HERE/'evidence')):raise SystemExit('STOP')
                ids=range(start,start+8); index=[schedule(n,cue)[step] for n in ids]
                x=np.array([[items[k]] for k in index]); mark=fingerprint(state)
                blind,keys=model.read(x,state); pre=rank(blind)
                assert fingerprint(state)==mark
                labels=[feedback(n,k,step,rules[n],cue) for n,k in zip(ids,index)]
                y=np.array(labels)[:,None]+1; stats=[None]*8
                if step<6 and mode=='shield':history[:,step]=x[:,0]
                if step>=6:
                    stats=remove(model,x,state,keys)
                else:
                    fixed={k:v for k,v in state.items() if k not in {s+'U2' for s in SITES}}
                    other=fingerprint(fixed)
                    for s in SITES:state[s+'U2'].fill(0)
                    assert other==fingerprint(fixed)
                mid=[stamp(state,i) for i in range(8)]; mark=fingerprint(state)
                z=model.teach(x,y,state,True)
                assert mark==fingerprint(state)
                protected=protect(model,history,x,state,z['state']) if step>=6 and mode=='shield' else [None]*8
                reset(state);state=z['state']
                assert fingerprint(state)!=mark
                reads=inspect(model,state,questions)
                for i,r in enumerate(batch):
                    r['steps'].append(dict(item=index[i],receipt=labels[i],pre=pre[i,0].tolist(),
                        native=z['scores'][i,0].tolist(),prepared=mid[i],projection=stats[i],protection=protected[i],end=stamp(state,i),read=reads[i]))
        finally:reset(state);history.fill(0)
        rows.extend(batch)
    model.check();guard()
    doc=dict(seed=seed,first=cue,mode=mode,questions=questions,rows=rows,identity=model.meta,projection=model.projection,
             extra=model.extra,historyBytes=history.nbytes//8,personalBytes=personal,keyGap=model.keygap,reverseGap=model.gap32)
    dest.mkdir(exist_ok=True)
    with (dest/f'{seed}-c{cue}-{mode}.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(doc,sort_keys=True).encode(),mtime=0))
    print('Verified 24 continuous nine-step episodes',seed,cue,mode,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=cli();p.add_argument('cue',type=int,choices=(34,35));p.add_argument('mode',choices=('clear','shield'));run(**vars(p.parse_args()))
