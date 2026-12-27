"""T1245. Replicate the T1244 projection in a different curriculum."""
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
            assert a>0 and b/a<=1e-4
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


def curriculum():
    a=list(permutations(range(4),3)); b=a.copy(); rng=random.Random(124500)
    first=dict(old31()); second=dict(old34()); third={z[:3]:z[3:] for z in prior_pairs()}
    for _ in range(100000):
        rng.shuffle(b)
        if all(y not in (x,tuple((i+1)%4 for i in x),first[x],second[x],third[x]) for x,y in zip(a,b)):
            return [x+y for x,y in zip(a,b)]
    raise ValueError('pairing failed')


def inspect(model,state,questions):
    mark=fingerprint(state); x=np.tile(np.array(questions),(8,1,1))
    a,_=model.read(x,state); rev,_=model.read(x[:,::-1].copy(),state,4)
    assert np.max(np.abs(rank(a)-rank(rev)[:,::-1]))<1e-4 and fingerprint(state)==mark
    assert np.array_equal(rank(a).argmax(-1),rank(rev)[:,::-1].argmax(-1))
    out=[dict(state=stamp(state,i),score=model.last['whiten'][i].tolist(),rank=rank(a)[i].tolist(),
              **{k:a[k][i].tolist() for k in ('scope','fraction','coverage','value','before')}) for i in range(8)]
    model.last=None
    return out


def run(dest,base,gate,seed,arm,trained,cue):
    basecode=(HERE.parent/'erase_1244/probe.py').read_bytes().replace(b'\r\n',b'\n')
    part=basecode[basecode.index(b'def remove('):basecode.index(b'def curriculum(')]
    assert part in Path(__file__).read_bytes().replace(b'\r\n',b'\n')
    guard(); model=Reader(base,gate,seed,arm,trained)
    items=[[a,26,34] for a in (19,16,18)]+[[17,a,35] for a in (24,27,25)]
    questions=[[17,26,34],[17,26,35]]+items+list(prior.OLD)
    rules=curriculum(); rows=[]
    for start in (0,8,16):
        state=net.start(model.p,8); batch=[dict(initial=stamp(state,i),steps=[]) for i in range(8)]
        personal=sum(x.nbytes for x in state.values())//8
        try:
            for step in range(7):
                guard()
                if (HERE/'STOP').exists():raise SystemExit('STOP')
                index=[3*(1-n%2)+(n//2+1)%3 if step==6 else 3*((step+cue)%2)+step//2 for n in range(start,start+8)]
                x=np.array([[items[i]] for i in index]); mark=fingerprint(state)
                blind,keys=model.read(x,state); pre=rank(blind)
                # The only data returned by the environment are this event's receipts.
                labels=[]
                for n,i in enumerate(index,start):
                    pos=3*(1-n%2)+(n//2+1)%3
                    actual=3*(i//3)+(i+2)%3 if step<6 and i==pos else i
                    labels.append(rules[n][actual])
                y=np.array(labels)[:,None]+1
                if step==6:
                    off=model.teach(x,y,state,False)
                    assert mark==fingerprint(state)==fingerprint(off['state'])
                    assert inspect(model,off['state'],questions)==[r['before'] for r in batch]
                    reset(off['state'])
                    ordinary=model.teach(x,y,state,True)
                    assert np.array_equal(ordinary['scores'],off['scores'])
                    baseline=inspect(model,ordinary['state'],questions)
                    reset(ordinary['state']);assert mark==fingerprint(state)
                    for i,r in enumerate(batch):r['baseline']=baseline[i]
                    stats=remove(model,x,state,keys)
                    for i,r in enumerate(batch):
                        r['erase']=stats[i];r['interim']=stamp(state,i)
                        r['nativePre']=off['scores'][i,0].tolist()
                    mark=fingerprint(state)
                z=model.teach(x,y,state,True)
                control=model.teach(x,y,state,False); alt=model.teach(x,y%4+1,state,False)
                assert mark==fingerprint(state)==fingerprint(control['state'])==fingerprint(alt['state'])
                assert np.array_equal(z['scores'],control['scores']) and np.array_equal(z['scores'],alt['scores'])
                reset(control['state'],alt['state'],state);state=z['state']
                assert fingerprint(state)!=mark
                for i,r in enumerate(batch):
                    r['steps'].append(dict(item=index[i],receipt=labels[i],pre=pre[i,0].tolist(),
                        native=z['scores'][i,0].tolist(),updated=stamp(state,i)))
                if step in (5,6):
                    reads=inspect(model,state,questions)
                    for i,r in enumerate(batch):r['before' if step==5 else 'after']=reads[i]
        finally:reset(state)
        rows.extend(batch)
    model.check();guard()
    doc=dict(seed=seed,first=cue,questions=questions,rows=rows,identity=model.meta,projection=model.projection,
             extra=model.extra,personalBytes=personal,keyGap=model.keygap,reverseGap=model.gap32)
    dest.mkdir(exist_ok=True)
    with (dest/f'{seed}-c{cue}.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(doc,sort_keys=True).encode(),mtime=0))
    print('Verified 24 episodes, seven writes, no-write controls and reverse probes',seed,cue)


if __name__=='__main__':
    p=cli();p.add_argument('cue',type=int,choices=(34,35));run(**vars(p.parse_args()))
