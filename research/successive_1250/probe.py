"""T1250. One continuous stream, all questions measured after every receipt."""
from pathlib import Path
from itertools import permutations
import sys, random, gzip, json
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'mixed_1234'))
from mixed import Reader, prior, guard, cli, pairs as old34, old_pairs as old31
from span import reset, rank, stamp, net, np, fingerprint


from span import SITES


def remove(model,x,state,keys):
    """Only x and the current matrices are used. No feedback labels or answer keys."""
    fixed={k:fingerprint({k:v}) for k,v in state.items() if k not in {s+'F2' for s in SITES}}
    precise=model.precise_keys(x,keys);stats=[{} for _ in range(len(x))]
    for s in SITES:
        q=net.Tensor(precise[s].astype(float))
        h=net.gelu(q@model.p[s+'F1'].astype(float)).v.astype(float)
        w=h@model.maps32[s]; ht=h.transpose(0,2,1)
        den=w@ht
        assert np.isfinite(den).all() and den.min()>0
        key=s+'F2'; init=model.p[key].astype(float)
        d=state[key].astype(float)-init; before=w@d
        correction=ht@(before/den)
        state[key][...]=init+(d-correction)
        after=w@(state[key].astype(float)-init)
        for i,entry in enumerate(stats):
            a=float(np.linalg.norm(before[i]));b=float(np.linalg.norm(after[i]))
            assert b<=max(1e-6,1e-4*a)
            entry[s]=dict(before=a,after=b,den=float(den[i,0,0]),change=float(np.linalg.norm(correction[i])))
    assert all(fingerprint({k:state[k]})==v for k,v in fixed.items())
    return stats


def prior_pairs():
    a=list(permutations(range(4),3)); b=a.copy(); rng=random.Random(124200)
    first=dict(old31()); second=dict(old34())
    for _ in range(100000):
        rng.shuffle(b)
        if all(y not in (x,tuple((i+1)%4 for i in x),first[x],second[x]) for x,y in zip(a,b)):
            return [x+y for x,y in zip(a,b)]
    raise ValueError('pairing failed')


def pairs45():
    a=list(permutations(range(4),3)); b=a.copy(); rng=random.Random(124500)
    first=dict(old31()); second=dict(old34()); third={z[:3]:z[3:] for z in prior_pairs()}
    for _ in range(100000):
        rng.shuffle(b)
        if all(y not in (x,tuple((i+1)%4 for i in x),first[x],second[x],third[x]) for x,y in zip(a,b)):
            return [x+y for x,y in zip(a,b)]
    raise ValueError('pairing failed')


def pairs48():
    a=list(permutations(range(4),3)); b=a.copy(); rng=random.Random(124800)
    excluded=[dict(old31()),dict(old34()),{v[:3]:v[3:] for v in prior_pairs()}, {v[:3]:v[3:] for v in pairs45()}]
    for _ in range(100000):
        rng.shuffle(b)
        if all(y not in (x,tuple((i+1)%4 for i in x),*(e[x] for e in excluded)) for x,y in zip(a,b)):
            return [x+y for x,y in zip(a,b)]
    raise ValueError('pairing failed')


def curriculum():
    a=list(permutations(range(4),3));b=a.copy();rng=random.Random(125000)
    excluded=[dict(old31()),dict(old34())]+[{r[:3]:r[3:] for r in fn()} for fn in (prior_pairs,pairs45,pairs48)]
    for _ in range(100000):
        rng.shuffle(b)
        if all(y not in (x,tuple((v+1)%4 for v in x),*(d[x] for d in excluded)) for x,y in zip(a,b)):
            return [x+y for x,y in zip(a,b)]
    raise AssertionError('no pairing')


def inspect(model,state,questions):
    mark=fingerprint(state); x=np.tile(np.array(questions),(8,1,1))
    a,_=model.read(x,state); rev,_=model.read(x[:,::-1].copy(),state,4)
    assert np.max(np.abs(rank(a)-rank(rev)[:,::-1]))<1e-4 and fingerprint(state)==mark
    assert np.array_equal(rank(a).argmax(-1),rank(rev)[:,::-1].argmax(-1))
    out=[dict(state=stamp(state,i),score=model.last['whiten'][i].tolist(),rank=rank(a)[i].tolist(),
              **{k:a[k][i].tolist() for k in ('scope','fraction','coverage','value','before')}) for i in range(8)]
    model.last=None
    return out


def schedule(n,cue):
    indices=[]; count=[0,0]
    for letter in ('XXXYYY','XYXYXY','XXYYXY')[n//8]:
        side=(cue+(letter=='Y'))%2
        indices.append(3*side+count[side]);count[side]+=1
    side=1-n%2;pos=(n//2+2)%3
    return indices+[3*side+pos,3*(1-side)+(pos+1)%3,3*side+(pos+2)%3]


def feedback(n,slot,step,rule,cue):
    if step<6 and slot==schedule(n,cue)[6]:
        return rule[(slot//3)*3+(slot+1+(n//8)%2)%3]
    if step>=7:
        # Synthetic environment changes a taught value. The new observation
        # equals the formerly absent class. The new target is never supplied.
        start=3*(slot//3)
        return next(v for v in range(4) if v not in rule[start:start+3])
    return rule[slot]


def run(dest,base,gate,seed,arm,trained,cue,mode):
    guard(); model=Reader(base,gate,seed,arm,trained)
    items=[[a,25,34] for a in (18,16,17)]+[[19,a,35] for a in (27,24,26)]
    questions=[[19,25,34],[19,25,35]]+items+list(prior.OLD)
    rules=curriculum(); rows=[]
    for start in (0,8,16):
        state=net.start(model.p,8); batch=[dict(initial=stamp(state,i),steps=[]) for i in range(8)]
        personal=sum(v.nbytes for v in state.values())//8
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
                if step>=6:
                    stats=remove(model,x,state,keys)
                elif mode=='clear':
                    fixed={k:v for k,v in state.items() if k not in {s+'U2' for s in SITES}}
                    other=fingerprint(fixed)
                    for s in SITES:state[s+'U2'].fill(0)
                    assert other==fingerprint(fixed)
                mid=[stamp(state,i) for i in range(8)]; mark=fingerprint(state)
                z=model.teach(x,y,state,True)
                control=model.teach(x,y,state,False); alt=model.teach(x,y%4+1,state,False)
                assert mark==fingerprint(state)==fingerprint(control['state'])==fingerprint(alt['state'])
                assert np.array_equal(z['scores'],control['scores']) and np.array_equal(z['scores'],alt['scores'])
                reset(control['state'],alt['state'],state);state=z['state']
                assert fingerprint(state)!=mark
                reads=inspect(model,state,questions)
                for i,r in enumerate(batch):
                    r['steps'].append(dict(item=index[i],receipt=labels[i],pre=pre[i,0].tolist(),
                        native=z['scores'][i,0].tolist(),prepared=mid[i],projection=stats[i],read=reads[i]))
        finally:reset(state)
        rows.extend(batch)
    model.check();guard()
    doc=dict(seed=seed,first=cue,mode=mode,questions=questions,rows=rows,identity=model.meta,projection=model.projection,
             extra=model.extra,personalBytes=personal,keyGap=model.keygap,reverseGap=model.gap32)
    dest.mkdir(exist_ok=True)
    with (dest/f'{seed}-c{cue}-{mode}.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(doc,sort_keys=True).encode(),mtime=0))
    print('Verified 24 continuous nine-step episodes',seed,cue,mode,flush=True)


if __name__=='__main__':
    p=cli();p.add_argument('cue',type=int,choices=(34,35));p.add_argument('mode',choices=('original','clear'));run(**vars(p.parse_args()))
