import numpy as np
from margin import solve
ARMS=('base','random','trained')


def extract(p,words,net):
    n,s,t=words.shape;last=(words!=0).sum(2).ravel()-1;row=np.arange(n*s)
    w={k:net.Tensor(v) for k,v in p.items()};off=np.zeros((n,s),np.float32)
    x=w['tokens'][words.reshape(n*s,t)]+w['position'][:t];state=net.start(p,n)
    for i in range(1,5):
        x=net.block(x,w,i)
        if i not in net.SITES:continue
        if i==4:
            v=net.norm(x);q=(net.direction(v@w['m4.q'])*1.6).v[row,last];route=(v@w['m4.router']).softmax().v[row,last]
        x,_,_,_,gate=net.memory(x,w,i,n,s,last,off,np.ones((n,s),int),off,state,'off',None,lambda:None)
    h=net.final_positions(x,last).v.astype(float).reshape(-1,128)
    coef=net.final_positions(gate,last).v.astype(float).reshape(-1,1)
    return np.concatenate([q,np.repeat(route,16,axis=1)*coef,h],axis=1)


def collect(p,q,net,tick):
    out=[]
    for v in np.split(q,8):tick();out.append(extract(p,v,net))
    return np.concatenate(out)


def gelu(z):
    a=.7978845608028654;c=.044715;t=np.tanh((z+c*z**3)*a)
    return .5*z*(1+t),.5*(1+t)+.5*z*(1-t*t)*a*(1+3*c*z*z)


def objective(data,w,ridge):
    q=data[:,:64];coef=data[:,64:96];g,d=gelu(q@w);v=g*coef;v-=v.mean(0)
    a=v.T@v/len(v)+ridge*np.eye(32);sign,ld=np.linalg.slogdet(a);assert sign>0
    grad=q.T@(d*coef*(v@np.linalg.inv(a)))*(2/len(v))
    return ld,grad


def fit(data,w0,seed,tick):
    rng=np.random.default_rng(seed);length=np.linalg.norm(w0,axis=0)
    def project(w):return w*(length/np.linalg.norm(w,axis=0))
    random=project(rng.normal(size=w0.shape));w=w0.copy();v=gelu(data[:,:64]@w)[0]*data[:,64:96];ridge=v.var(axis=0).mean()*1e-3
    direction=rng.normal(size=w.shape);direction/=np.linalg.norm(direction);eps=1e-5
    diff=(objective(data,w+eps*direction,ridge)[0]-objective(data,w-eps*direction,ridge)[0])/(2*eps)
    check=abs(diff-np.sum(objective(data,w,ridge)[1]*direction));assert check<1e-4
    trace=[];m=np.zeros_like(w);s=np.zeros_like(w)
    for j in range(1,161):
        if not j%10:tick()
        value,g=objective(data,w,ridge);trace.append(value);m=.9*m+.1*g;s=.999*s+.001*g*g
        w=project(w+.012*(m/(1-.9**j))/(np.sqrt(s/(1-.999**j))+1e-8))
    trace.append(objective(data,w,ridge)[0]);allw=np.stack([w0,random,w]).astype('f')
    np.testing.assert_allclose(np.linalg.norm(allw.astype(float),axis=1),np.tile(length,(3,1)),atol=1e-6)
    return dict(weights=allw,trajectory=np.array(trace),check=np.array(check),ridge=np.array(ridge))


def project(p,data,w0,w):
    q=data[:,:64];coef=data[:,64:96];base=data[:,96:];right=np.concatenate([p[f'm4.P{j}b'] for j in range(2)]).astype(float)
    orig=gelu(q@w0.astype(float))[0]*coef;new=gelu(q@w.astype(float))[0]*coef
    h=base+(new-orig)@right@p['m4.out'];scale=np.sqrt(np.square(h).mean(-1,keepdims=True)+1e-5)
    read=p['final'].astype(float)[:,None]*p['tokens'][1:5].T
    return new/scale,h@read/scale,p['m4.out']@read


def evaluate(p,fit,old,data,y,tick):
    values={};w0=fit['weights'][0];oldz=[]
    for arm,w in zip(ARMS,fit['weights']):
        _,prev,_=project(p,old,w0,w);oldz.append(prev)
        x,b,r=project(p,data,w0,w);x=x.reshape(16,16,32);b=b.reshape(16,16,4)
        delta,lam,low,norm,gap=solve(x,b,r,y,.05,tick)
        limited=(delta*np.minimum(1.,3.59999/norm)[:,None,None]).astype('f')
        values.update({arm:limited,arm+'norm':norm,arm+'low':low,arm+'gap':gap,arm+'scores':b+x@limited@r,arm+'x':x,arm+'b':b})
    return dict(**values,old=np.stack(oldz))


def stats(fit,d,z,y):
    rng=np.random.default_rng(111001);idx=rng.integers(16,size=(4000,16));hit={k:(z[k].argmax(-1)==y).mean(1) for k in ARMS};scores={}
    for j,k in enumerate(ARMS):
        v=hit['trained']-hit[k];ci=np.quantile(v[idx].mean(1),[.025,.975]);norm=d[k+'norm'];bound=d[k+'low'];assert np.all(np.linalg.norm(d[k].astype(float),axis=(1,2))<=3.6)
        scores[k]=dict(correct=int(hit[k].sum()*16),gain=[float(v.mean()),*ci.tolist()],norm=float(np.median(norm)),lower=float(np.median(bound)),impossible=int((bound>3.60001).sum()),gap=float(d[k+'gap'].min()),old_changed=int((d['old'][0].argmax(-1)!=d['old'][j].argmax(-1)).sum()),flips=int((d[k+'scores'].argmax(-1)!=z[k].argmax(-1)).sum()))
    ok=hit['trained'].mean()>=.9 and min(scores[k]['gain'][1] for k in ('base','random'))>0 and scores['trained']['old_changed']<=.05*256
    return dict(passed=bool(ok),results=scores,grad=float(fit['check']),objective=fit['trajectory'][[0,-1]].tolist())
