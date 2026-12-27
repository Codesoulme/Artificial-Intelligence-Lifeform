"""Check geometric identity, write timing and isolation before testing."""
from time import perf_counter_ns as clock
from scope import Reader,cli,net,prior,np,reset,fingerprint,SITES,stop,unit,predict,summary,OPTIONS
from energy import inputs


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
    disabled,_=model.read(x,off['state'])
    for v in (blank,disabled):
        assert not v['value'].any() and not v['scope'].any() and (v['mask']==-1).all()
        assert np.array_equal(v['scoped'],v['frozen'])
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
    linear=[];task=[];direct=[];values=[]
    recovered,categories=summary(model.p,on['state'],model.maps)
    for k in SITES:
        p=model.p
        # Independent, uncompressed regression evaluated by its training Gram kernel.
        a=unit(keys[k][0]);target=unit(p['tokens'][items[:,2]])
        dual=np.linalg.pinv((a@a.T)**2,rcond=1e-10)@target
        d=unit(on['state'][k+'F1'].astype(float)-p[k+'F1'],(1,2))
        lifted=d@d.transpose(0,2,1)
        independent=np.square(a@d).sum(-1)@dual
        linear.append(float(abs(independent-predict(lifted,model.maps[k])).max()))
        key=unit(on['keys'][k][:,0])
        expected=(key@a.T)**2@dual
        direct.append(expected)
        task.append(float(abs(expected-independent).max()))
        # The second update is a scaled outer product with the prediction residual.
        x0=net.Tensor(on['keys'][k])
        hidden=net.gelu(x0@p[k+'F1'])
        prediction=(hidden@p[k+'F2']).v
        target=net.direction(net.Tensor(p[k+'values'][y])).v
        residual=unit((prediction-target)[:,0])
        values.append(np.square(residual@unit(p[k+'values'][list(OPTIONS)]).T))
    sc=float(abs(recovered-unit(np.mean(direct,axis=0))).max())
    vc=float(abs(categories-np.mean(values,axis=0)).max())
    assert max(linear)<=1e-7 and max(*task,sc,vc)<=1e-5
    assert np.array_equal(r['value'][:,0],categories)
    model.check()
    report=dict(identity=model.meta,spec=model.spec,linear=linear,task=task,taskError=sc,valueError=vc,fit=model.fit,initial=initial,updated=mark,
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
