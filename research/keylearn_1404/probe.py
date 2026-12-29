"""Train a factorized key on synthetic write/read histories, then freeze it for new inputs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from keylearn_1404.train import read,save,split,episodes
from response_1267.probe import Reader,check,net,np,fingerprint
from scope import blind,OPTIONS


def features(model,refs):
    batch = blind(refs[None])
    expected = model.forward(batch,None)['scores'][0]
    p = {k:net.Tensor(v) for k,v in model.p.items()}
    s = len(refs)
    x = p['tokens'][refs]+p['position'][:3]
    early = x.v.copy()
    for layer in range(1,5):
        x = net.block(x,p,layer)
        if layer in (2,4):
            x,_,_,_,_ = net.memory(x,p,layer,1,s,np.full(s,2),batch[1].astype(x.v.dtype),
                batch[2],batch[3].astype(x.v.dtype),None,'off',None,check)
    decoder = (model.p['tokens'][list(OPTIONS)]*model.p['final']).astype(float).T
    last = x.v[:,2].astype(float)
    actual = (last@decoder)/np.sqrt((last**2).mean(1,keepdims=True)+1.e-5)
    gap = float(abs(actual-expected).max())
    assert gap<1.e-4
    def rms(a):
        v = a.astype(float).transpose(1,0,2)
        return v/np.sqrt((v**2).mean(-1,keepdims=True)+1.e-6)
    return rms(x.v),rms(early),gap


def codes(x,w):
    activations = [a@b for a,b in zip(x,w)]
    norms = [np.sqrt((a*a).sum(1,keepdims=True)+1.e-9) for a in activations]
    u,v,z = axes = [a/n for a,n in zip(activations,norms)]
    keys = np.einsum('ia,ib,ic->iabc',u,v,z).reshape(len(u),32)
    def back(d):
        g = d.reshape(-1,4,4,2)
        grads = [np.einsum('iabc,ib,ic->ia',g,v,z),np.einsum('iabc,ia,ic->ib',g,u,z),
                 np.einsum('iabc,ia,ib->ic',g,u,v)]
        return [a.T@((r-y*(r*y).sum(1,keepdims=True))/n) for a,r,y,n in zip(x,grads,axes,norms)]
    return keys,back


def sample(rng,b):
    idx = rng.random((b,16)).argsort(1)[:,:8]
    ids = np.c_[idx,idx[:,[0,3,5]]]
    labels = rng.integers(0,4,size=ids.shape)
    labels[:,-1] = 4
    target = np.full((b,16),4)
    for q,v in zip(ids.T,labels.T):
        target[np.arange(b),q] = v
    one = np.vstack((np.eye(4),np.zeros(4)))
    return ids.T,one[labels.T],one[target]


def gradient(x,w,batch):
    keys,back = codes(x,w)
    ids,values,target = batch
    state = np.zeros((len(target),32,4))
    tape = []
    for q,value in zip(ids,values):
        k = keys[q]
        err = value-np.einsum('bi,bij->bj',k,state)
        tape.append((q,k,err,state))
        state = state+k[:,:,None]*err[:,None,:]
    diff = keys@state-target
    risk = float(np.mean(diff**2))
    dy = 2*diff/diff.size
    dk = np.einsum('bqv,biv->qi',dy,state)
    ds = keys.T@dy
    for q,k,err,old in reversed(tape):
        de = np.einsum('bi,bij->bj',k,ds)
        delta = np.einsum('bij,bj->bi',ds,err)-np.einsum('bij,bj->bi',old,de)
        np.add.at(dk,q,delta)
        ds = ds-k[:,:,None]*de[:,None,:]
    return risk,back(dk)


def fit_keys(x,seed,fit):
    assert x.shape==(3,16,128)
    rng = np.random.default_rng(24200000+seed)
    w = [rng.normal(0,1/np.sqrt(128),(128,c)) for c in (4,4,2)]
    start = [q.copy() for q in w]
    m,v = [[np.zeros_like(q) for q in w] for _ in range(2)]
    path = []
    for i in range(1,1+fit['steps']):
        if i%20==1:
            check()
        batch = sample(rng,fit['batch'])
        loss,grads = gradient(x,w,batch)
        if i==1:
            direction = [np.random.default_rng(24300000+j).normal(size=q.shape) for j,q in enumerate(w)]
            def along(eps):
                return gradient(x,[q+eps*a for q,a in zip(w,direction)],batch)[0]
            err = float(abs((along(1.e-6)-along(-1.e-6))/2.e-6-sum((a*d).sum() for a,d in zip(direction,grads))))
            assert err<1.e-5,err
        if i==1 or i%20==0:
            path.append([i,loss])
        for q,a,b,d in zip(w,m,v,grads):
            a[...] = .9*a+.1*d
            b[...] = .999*b+.001*d*d
            q -= fit['lr']*(a/(1-.9**i))/(np.sqrt(b/(1-.999**i))+1.e-8)
    return w,start,dict(path=path,gradient_error=err)


def stream(keys,seed,fit):
    state = np.zeros((16,32,4),np.float32)
    keys = keys.astype(np.float32)
    one = np.vstack((np.eye(4),np.zeros(4))).astype(np.float32)
    out = []
    try:
        for i,(idx,y) in enumerate(episodes(seed,fit)[1],1):
            current = keys[idx]
            err = one[y]-(current[:,None,:]@state)[:,0,:]
            state += current[:,:,None]*err[:,None,:]
            if i in fit['cuts']:
                scores = keys@state
                assert np.array_equal(scores,(keys[::-1]@state)[:,::-1]) or np.allclose(scores,(keys[::-1]@state)[:,::-1],atol=1.e-6)
                out.append(scores.tolist())
    finally:
        state.fill(0)
    assert not state.any()
    return dict(keys=keys.tolist(),scores=out,bytes=state[0].nbytes)


def run(dest,base,gate,seed,trained,fit):
    check()
    model = Reader(base,gate,seed,'cue',trained)
    mark = fingerprint(model.p)
    train,test = np.split(split(),2)
    x,early,gap = features(model,train)
    w,w0,deep = fit_keys(x,seed,fit)
    shallow,_,low = fit_keys(early,seed,fit)
    xt,et,gap2 = features(model,test)
    variants = {}
    for name,featureset,weights in [('deep',np.concatenate((xt,x),1),w),
        ('random',np.concatenate((xt,x),1),w0),('shallow',np.concatenate((et,early),1),shallow)]:
        keys = codes(featureset,weights)[0]
        variants[name] = stream(keys,seed,fit)
    assert fingerprint(model.p)==mark
    model.check()
    save(dest,str(seed)+'.json.gz',dict(seed=seed,train=train.tolist(),test=test.tolist(),
        variants=variants,deep=deep,shallow=low,gap=max(gap,gap2),weights=mark,
        projections={n:[a.tolist() for a in group] for n,group in [('deep',w),('shallow',shallow)]}))
    print('Finished frozen key transfer',seed)



if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest, base, gate, seed, trained, fit = sys.argv[1:]
    run(Path(dest), Path(base), Path(gate), int(seed), Path(trained), read(Path(fit)))
