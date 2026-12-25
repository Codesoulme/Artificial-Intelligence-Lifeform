"""Learn personal corrections from delayed answers, not from latent environment labels."""
import numpy as np
from trust1151 import (twins,carry,feed,forward,signals,state,Channel,policy,advance,
                       repair,assess,interval,EYE,N,T,LAG,GROUPS,softmax,revise)

ARMS=('gated','fixed','pooled','reset','shuffle','invert','forced_bad')
R=np.arange(N)
DRAW=np.zeros((T,N),int)


def curriculum(i):
    rng=np.random.default_rng(115400+i)
    axis=rng.integers(3,size=N);direction=rng.choice([-1,1],N)
    basis=np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])
    def permuted(x):return x[np.argsort(rng.random((4,N)),axis=0)]
    train=permuted(basis);test=permuted(-basis)
    order=np.argsort(rng.random((4,N)),axis=0);shuffle=test[order,R]
    invert=test.copy();invert[:,R,axis]*=-1;invert[:,R,(axis+1)%3]*=-1
    assert (train.prod(2)==1).all() and all((c.prod(2)==-1).all() for c in (test,shuffle,invert))
    assert (invert[:,R,axis]==-test[:,R,axis]).all()
    for c in (train,test,shuffle,invert):
        assert (c.sum(0)==0).all() and (np.einsum('tni,tnj->nij',c,c)==4*np.eye(3)).all()
    for j,cue in enumerate(np.concatenate([train,test])):
        # The simulator chooses the target world once. Interventions affect only the displayed cue.
        select=cue[R,axis]*direction>0
        worlds,_=twins(1300+8*i+j)
        (a,b,init),(aa,bb,other)=[worlds[k] for k in ('positive','negative')]
        assert np.array_equal(init,other) and np.array_equal(b['age'],bb['age'])
        def combine(x,y):return np.where(select.reshape((1,N)+(1,)*(x.ndim-2)),x,y)
        d={**a,**{k:combine(a[k],aa[k]) for k in ('claim','truth')}}
        e={k:combine(b[k],bb[k]) for k in ('age','past','current')}
        assert np.array_equal(d['claim']==e['current'],d['valid'])
        yield d,e,init,cue,(None if j<4 else (shuffle[j-4],invert[j-4])),axis,direction


def fit(logits,y,ages,cues,pooled=False):
    # Separate four-coefficient logistic offsets for current and delayed observations.
    x=np.concatenate([np.ones((*cues.shape[:2],1)),cues],2)
    if pooled:x[:,:,1:]=0.
    x=x.transpose(1,0,2);out=[]
    for bit in (0,1):
        use=((y>=0)&(ages==bit)).T
        w=np.zeros((N,4))
        def grad(w):
            z=logits.T+(x@w[:,:,None])[:,:,0];p=1/(1+np.exp(-z))
            g=(x.transpose(0,2,1)@((p-y.T)*use)[:,:,None])[:,:,0]+3*w
            h=x.transpose(0,2,1)@(x*(p*(1-p)*use)[:,:,None])+3*np.eye(4)
            return g,h
        for _ in range(10):
            g,h=grad(w);w-=np.linalg.solve(h,g[:,:,None])[:,:,0]
        assert np.max(np.abs(grad(w)[0]))<1.e-7
        # Directional derivative check on all individuals independently.
        v=np.array([.2,.5,-.7,.3]);base=w+.1*v
        def obj(a):
            z=logits.T+(x@a[:,:,None])[:,:,0]
            return ((np.logaddexp(0,z)-y.T*z)*use).sum(1)+1.5*(a*a).sum(1)
        np.testing.assert_allclose((obj(base+1.e-5*v)-obj(base-1.e-5*v))/2.e-5,grad(base)[0]@v,rtol=1.e-6,atol=1.e-6)
        out.append(w)
    return np.stack(out,axis=1)


def play(w,init,stream,cue,coef,mode,tick):
    mem=3*EYE[init];chan=Channel(N);pending=[];out=[];history=[];odds=[];calls=0
    logit=np.zeros(N);last=np.zeros(N);s=np.zeros(N)
    features=np.column_stack((np.ones(N),cue))
    for t,(key,claim,explore,age,draw,sensor,resolve) in enumerate(stream):
        if t%24==0:tick()
        if t%4==0:used=np.zeros(N,bool)
        act=policy('active',t%4,used,age,mem[R,key].argmax(1)!=claim);used|=act
        old=pending.pop(0) if t>=LAG else None
        y=resolve(old['query']) if old else np.full(N,-1)
        if old:logit=revise(logit,old['probs'],y)
        alpha=1/(1+np.exp(-logit)) if mode=='gated' else np.full(N,float(mode=='fixed'))
        s=state(w,s,signals(last,old['age'] if old else last,y,'context'))[0];last=2.*age-1
        p=advance(chan,t,key,claim,y,explore,age,act,lambda sel:sensor(act,sel));past=p['past'];before=mem[R,past].argmax(1)
        if old:
            assert np.array_equal(old['key'],past) and np.array_equal(old['query'],p['msg'])
            live=y>=0;idx=R[live];mem[idx,past[live]]=repair(old['proposal'][live],old['query'][live],y[live])[0]
            for h in pending:
                take=live&(h['key']==past);idx=R[take]
                if not len(idx):continue
                z=forward(w,h['x'][take],mem[idx,past[take]],h['s'][take])[0]
                z+=h['residual'][take];h['proposal'][take]=z;mem[idx,past[take]]=z;calls+=len(idx)
        mid=mem[R,past].argmax(1);prior=mem[R,key].argmax(1)
        z=forward(w,p['x'],mem[R,key],s)[0];calls+=N
        delta=(coef[R,age.astype(int)]*features).sum(1)
        raw=softmax(z)[R,prior];base=np.log(raw)-np.log1p(-raw);odds.append(base)
        probs=np.column_stack([1/(1+np.exp(-base-delta)),raw])
        residual=(delta*alpha)[:,None]*EYE[prior];z=z+residual;mem[R,key]=z
        chan.ring[t%LAG,:,1]=prior;history.append(alpha)
        pending.append(dict(key=key,query=prior,x=p['x'],proposal=z,s=s,age=last,probs=probs,residual=residual))
        out.append(np.column_stack([before,mid,prior,mem.argmax(2),act,p['sel'],p['bits'],prior,y]).astype('i1'))
    return np.stack(out),np.stack(odds),np.stack(history),calls


def support(w,lessons,g,tick,check):
    buf=[];cost=0
    for d,e,init,cue,*_ in lessons:
        stream=feed(d,e,g,'age',DRAW)
        tr,logits,_,calls=play(w,init,stream,cue,np.zeros((N,2,4)),'reset',tick);cost+=calls
        if check:
            ref,n,_=carry(w,'context',init,feed(d,e,g,'age',DRAW),np.zeros(N),tick)
            assert n==calls and np.array_equal(ref,tr)
        y=tr[LAG:,:,21];assert (tr[:LAG,:,21]==-1).all()
        buf.append((logits[:-LAG],y,e['age'][:-LAG],np.broadcast_to(cue,(T-LAG,N,3))))
    data=[np.concatenate(a) for a in zip(*buf)]
    if check:assert not fit(data[0],np.full_like(data[1],-1),*data[2:]).any()
    return fit(*data),fit(*data,pooled=True),dict(calls=cost,labels=int((data[1]>=0).sum()))


def summarize(d,e,init,g,tr,weights,calls):
    q,acc=assess(d,e,init,'age',g,tr,calls);q.pop('pairs')
    right=tr[np.arange(T)[:,None],R,3+d['keys']]==e['current']
    q.update(early=int(right[1:17].sum()),correct=int(right.sum()),weight16=float(weights[16].mean()),weight95=float(weights[-1].mean()),calls=calls)
    return q,np.stack([right[1:17].mean(0),right.mean(0),acc])


def success(q):
    return q['late']>.9 and q['hit']>.6*q['affected'] and q['wrong']<=.05*q['negative'] and q['miss']<=.1*q['need']


def evaluate(i,w,tick=lambda:None,check=False):
    worlds=list(curriculum(i));groups={};params={}
    for g in GROUPS:
        coef,pool,meta=support(w,worlds[:4],g,tick,check);params[g]=dict(cue=coef.tolist(),pooled=pool.tolist())
        axis,direction=worlds[0][-2:];strength=coef[:,0,1:]-coef[:,1,1:]
        found=np.abs(strength).argmax(1)==axis;meta.update(axis=int(found.sum()),signed=int((found&(strength[R,axis]*direction>0)).sum()))
        cases=[];per={a:[] for a in ARMS}
        for j,(d,e,init,cue,(shuffle,invert),_,_) in enumerate(worlds[4:]):
            scores={}
            for a in ARMS:
                x=shuffle if a=='shuffle' else invert if a in ('invert','forced_bad') else cue
                k=pool if a=='pooled' else coef
                mode='reset' if a=='reset' else 'fixed' if a in ('fixed','forced_bad','pooled') else 'gated'
                tr,_,history,n=play(w,init,feed(d,e,g,'age',DRAW),x,k,mode,tick)
                if check and a=='reset':
                    ref,calls,_=carry(w,'context',init,feed(d,e,g,'age',DRAW),np.zeros(N),tick)
                    assert np.array_equal(ref,tr) and calls==n
                if check and a in ('gated','invert'):
                    rt,_,h,count=play(w,init,feed(d,e,g,'age',DRAW,tr),x,k,mode,tick)
                    assert np.array_equal(tr,rt) and np.array_equal(h,history) and count==n
                    if j==0:
                        def missing():
                            for step in feed(d,e,g,'age',DRAW):yield (*step[:-1],lambda q:np.full(N,-1))
                        assert (play(w,init,missing(),x,k,mode,tick)[2]==.5).all()
                scores[a],values=summarize(d,e,init,g,tr,history,n);per[a].append(values)
            cases.append(scores)
        means={a:np.mean(x,axis=0) for a,x in per.items()}
        diff={a:[interval(v) for v in means['gated']-means[a]] for a in ARMS}
        def total(a,key):return sum(q[a][key] for q in cases)
        gain=all(diff[a][j][0]>0 for a in ('reset','pooled','shuffle') for j in (0,1))
        robust=total('invert','correct')>=total('reset','correct') and total('invert','correct')>total('forced_bad','correct') and total('invert','damage_time')<=total('reset','damage_time')
        groups[g]=dict(training=meta,cases=cases,diff=diff,gain=gain,robust=robust,absolute=[success(q['gated']) for q in cases],passed=gain and robust)
    return dict(groups=groups,passed=all(v['passed'] for v in groups.values())),params
