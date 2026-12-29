"""Separate the effects of scaling the frozen features and supervising within-position similarity."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from axiscue_1405.train import read,save,split,episodes
from keylearn_1404.probe import Reader,check,np,fingerprint,features,codes,sample,gradient as memory_gradient


def standard(x):
    mean = x.mean(1,keepdims=True)
    scale = np.sqrt(np.mean((x-mean)**2,axis=(1,2),keepdims=True)+1.e-10)
    def transform(z):
        bias = np.full((*z.shape[:2],1),np.sqrt(32.))
        return np.concatenate(((z-mean)/scale,bias),2)
    return transform,dict(mean=mean[:,0].tolist(),scale=scale[:,0,0].tolist())


def gradient(x,w,batch,tokens,weight):
    loss,grads = memory_gradient(x,w,batch)
    if weight:
        for a,p,g,label in zip(x,w,grads,tokens.T):
            y = a@p
            divisor = np.sqrt((y*y).sum(1,keepdims=True)+1.e-9)
            axis = y/divisor
            diff = axis@axis.T-(label[:,None]==label)
            loss += weight*float((diff**2).mean())/3
            grad = 4*weight*(diff@axis)/(3*diff.size)
            g += a.T@((grad-axis*(grad*axis).sum(1,keepdims=True))/divisor)
    return loss,grads


def fit_keys(x,seed,fit,tokens,weight):
    assert x.shape[:2]==(3,16) and tokens.shape==(16,3)
    rng = np.random.default_rng(24200000+seed)
    w = [rng.normal(0,1/np.sqrt(128),(128,c)) for c in (4,4,2)]
    if x.shape[2]==129:
        w = [np.vstack((q,rng.normal(0,1/np.sqrt(128),(1,q.shape[1])))) for q in w]
        rng = np.random.default_rng(24200000+seed)
        for width in (4,4,2):
            rng.normal(0,1/np.sqrt(128),(128,width))
    start = [q.copy() for q in w]
    m,v = [[np.zeros_like(q) for q in w] for _ in range(2)]
    path = []
    for i in range(1,1+fit['steps']):
        if i%20==1:
            check()
        batch = sample(rng,fit['batch'])
        loss,grads = gradient(x,w,batch,tokens,weight)
        if i==1:
            direction = [np.random.default_rng(24300000+j).normal(size=q.shape) for j,q in enumerate(w)]
            def along(eps):
                return gradient(x,[q+eps*a for q,a in zip(w,direction)],batch,tokens,weight)[0]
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
    transform,stats = standard(x)
    normalized = transform(x)
    projections,logs = {},{}
    for name,z,use_axis in [('plain',x,False),('axis',x,True),('scale',normalized,False),
                            ('joint',normalized,True),('shallow',early,True)]:
        w,w0,log = fit_keys(z,seed,fit,train,fit['axis_weight'] if use_axis else 0.)
        projections[name] = w
        logs[name] = log
        if name=='joint':
            projections['random'] = w0
    xt,et,gap2 = features(model,test)
    full = np.concatenate((xt,x),1)
    variants = {}
    for name,weights in projections.items():
        z = transform(full) if name in ('joint','scale','random') else full
        if name=='shallow':
            z = np.concatenate((et,early),1)
        keys = codes(z,weights)[0]
        variants[name] = stream(keys,seed,fit)
    assert fingerprint(model.p)==mark
    model.check()
    save(dest,str(seed)+'.json.gz',dict(seed=seed,train=train.tolist(),test=test.tolist(),
        variants=variants,logs=logs,stats=stats,gap=max(gap,gap2),weights=mark,
        projections={n:[a.tolist() for a in group] for n,group in projections.items()}))
    print('Compared projection training',seed)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest, base, gate, seed, trained, fit = sys.argv[1:]
    run(Path(dest), Path(base), Path(gate), int(seed), Path(trained), read(Path(fit)))
