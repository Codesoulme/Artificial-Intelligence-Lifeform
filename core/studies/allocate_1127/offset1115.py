import numpy as np
from condition1110 import objective,gelu
from preserve1111 import calibrate,replace
from budget1113 import optimize,lower
from stream1109 import ci,N
ARMS=('prior','longer','offset')

def setup(p,old,w):
    h=old[:,96:];scale=np.sqrt(np.square(h).mean(1,keepdims=True)+1e-5)
    read=p['final'].astype(float)[:,None]*p['tokens'][1:5].T
    c=np.eye(4)-np.ones((4,4))/4
    target=-(h@read/scale)@c@np.linalg.pinv(p['m4.out']@read@c)
    x=gelu(old[:,:64]@w)[0]*old[:,64:96]/scale
    return dict(scale=scale,target=target,reg=np.array(.01*np.sum(x*x)/32))

def criterion(old,w,ridge,s,weight):
    v,g=objective(old,w,ridge);q=old[:,:64];coef=old[:,64:96]/s['scale'];act,d=gelu(q@w)
    x=act*coef;reg=s['reg'];y=s['target'];den=np.sum(y*y)
    u=np.linalg.solve(x.T@x+reg*np.eye(32),x.T@y);e=x@u-y
    loss=(np.sum(e*e)+reg*np.sum(u*u))/den
    grad=q.T@(d*coef*(e@u.T))*(2/den)
    return np.array([v,loss,v-weight*loss]),g-weight*grad

def train(old,w0,w,ridge,s,tick):
    length=np.linalg.norm(w0,axis=0);rng=np.random.default_rng(111501)
    direction=rng.normal(size=w.shape);direction/=np.linalg.norm(direction);eps=1.e-5
    def f(a):return criterion(old,a,ridge,s,32.)
    err=abs((f(w+eps*direction)[0][-1]-f(w-eps*direction)[0][-1])/(2*eps)-(direction*f(w)[1]).sum())
    assert err<1.e-4
    weights=[w];trace=[]
    for alpha in (0.,32.):
        a=w.copy();m=np.zeros_like(w);v=np.zeros_like(w);part=[]
        for j in range(1,161):
            if j%10==0:tick()
            value,g=criterion(old,a,ridge,s,alpha);part.append(value)
            m=.9*m+.1*g;v=.999*v+.001*g*g
            a+=.012*(m/(1-.9**j))/(np.sqrt(v/(1-.999**j))+1e-8)
            a*=length/np.linalg.norm(a,axis=0)
        part.append(criterion(old,a,ridge,s,alpha)[0]);trace.append(part);weights.append(a)
    result=np.stack(weights).astype('f')
    np.testing.assert_allclose(np.linalg.norm(result.astype(float),axis=1),np.tile(length,(3,1)),atol=1.e-6)
    return dict(weights=result,trace=np.array(trace),err=np.array(err))

def questions(q,ix):
    from retrieve1107 import vocabulary
    a=vocabulary().reshape(96,10);b=np.zeros_like(a)
    chars='□东南西北'+'松竹兰梅柳枫杏梨风雨霜雪河溪山海'+''.join(sorted(set('我见到了刚看找到听说别人想问请查一下在哪的是')))+'白夜班'
    b[:,:2]=a[:,:2];b[:,2:4]=a[:,5:7];b[:,4:9]=[chars.index(c) for c in '我想问一下']
    rng=np.random.default_rng(111502);rank=rng.random((N,96));rank[np.arange(N)[:,None],ix]=2
    hold=rank.argsort(1)[:,:24];assert not np.any((hold[:,:,None]==ix[:,None,:]))
    return dict(canonical=q[ix],first=a[ix],second=b[ix],hold=q[hold])

def solve_all(params,q,y,net,tick):
    from train import project
    x,b,fac,_=project(params,q.reshape(8,12,10),net)
    r=params['m4.out']@(params['final'].astype(float)[:,None]*params['tokens'][1:5].T)
    bank=dict(x=(x*fac).reshape(96,96)[:,64:],b=b.reshape(96,4),r=r)
    w,f,g,e=optimize(bank,y,tick);bounds=lower(bank,y,tick)
    return dict(delta=w,bounds=bounds,pred=(bank['b']+bank['x']@w@r).argmax(-1))

def stats(m,z,y,ix,orig,reference):
    target=y[np.arange(N)[:,None],ix];r={};hit={};ok=True
    for k in ARMS:
        assert np.max(np.linalg.norm(m[k+'delta'].astype(float),axis=(1,2)))<=3.6
        pred=z[k+'canonical'].argmax(-1);hit[k]=(pred==target).mean(1)
        flips=int((pred!=m[k+'pred'][np.arange(N)[:,None],ix]).sum());ok=ok and flips==0
        scores={t:int((z[k+t].argmax(-1)==target).sum()) for t in ('canonical','first','second')}
        scores.update(flips=flips,changed=int((z[k+'old'].argmax(-1)!=orig.argmax(-1)).sum()),untaught=int((z[k+'hold'].argmax(-1)!=z[k+'public'].argmax(-1)).sum()),bounds=(m[k+'bounds']>3.60001).sum(1).tolist())
        r[k]=scores
    np.testing.assert_array_equal(z['priorcanonical'].argmax(-1),reference.argmax(-1))
    diff={k:ci(hit['offset']-hit[k]) for k in ARMS[:2]};s=r['offset']
    good=ok and min(v[1] for v in diff.values())>0 and min(s[t] for t in ('canonical','first','second'))>=.9*target.size and s['untaught']<=.05*target.size and s['changed']<=.05*256
    return dict(passed=bool(good),results=r,diff=diff,trace=m['trace'][:,[0,-1]].tolist(),err=float(m['err']))
