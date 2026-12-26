"""Check geometric identity, write timing and isolation before testing."""
from time import perf_counter_ns as clock
from energy import Reader,cli,net,prior,np,inputs,reset,fingerprint,SITES,stop


def check(dest,base,gate,seed,arm,trained):
    start=clock()
    model=Reader(base,gate,seed,arm,trained)
    items=inputs(seed,arm)[:,0];x=items[items[:,2]!=32,None];assert len(x)==8
    tests=np.broadcast_to(items,(8,24,3)).copy()
    s=net.start(model.p,8);initial=fingerprint(s)
    y=1+np.arange(8)[:,None]%4
    blank,_=model.read(x,s)
    assert not blank['energy'].any() and np.array_equal(blank['before'],blank['after'])
    off=model.teach(x,y,s,False);on=model.teach(x,y,s);swap=model.teach(x,y%4+1,s)
    assert np.array_equal(off['scores'],on['scores']) and np.array_equal(swap['scores'],on['scores'])
    assert initial==fingerprint(off['state'])
    mark=fingerprint(on['state'])
    assert len({mark,fingerprint(swap['state']),initial})==3
    r,keys=model.read(tests,on['state'])
    fake,_=model.read(tests,on['state'],4)
    assert all(np.array_equal(r[k],fake[k]) for k in r)
    assert mark==fingerprint(on['state']) and initial==fingerprint(s)
    errors={};scales={}
    for j,k in enumerate(SITES):
        a=keys[k].astype(float);b=on['keys'][k].astype(float)
        assert np.array_equal(b,swap['keys'][k])
        cosine=(a*b).sum(-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1))
        errors[k]=float(abs(cosine**2-r['energy'][:,:,j]).max())
        change=on['state'][k+'F1'].astype(float)-model.p[k+'F1']
        scales[k]=np.linalg.norm(change,axis=(1,2)).tolist()
        assert errors[k]<=1e-5 and min(scales[k])>0
        assert not np.shares_memory(on['state'][k+'F1'],s[k+'F1'])
    model.check()
    report=dict(identity=model.meta,fit=model.fit,initial=initial,updated=mark,
                swap=fingerprint(swap['state']),errors=errors,scales=scales,
                first=on['scores'].tolist(),empty=blank['empty'].tolist())
    reset(s,on['state'],off['state'],swap['state'])
    stop();dest.mkdir()
    prior.dump(dest/'check.json',report)
    prior.dump(dest/'time.json',dict(ns=clock()-start))
    print('checked',seed,arm,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    check(**vars(cli().parse_args()))
