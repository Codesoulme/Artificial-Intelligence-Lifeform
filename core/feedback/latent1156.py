"""Discover two classes of prior experience and track unannounced changes."""
import numpy as np
from cue1154 import (R,N,T,LAG,DRAW,EYE,GROUPS,Channel,policy,advance,repair,forward,signals,state,
                     curriculum,feed,revise,play,fit,interval,summarize,success,twins)
from recall1155 import recall,train

ARMS=('track','persist','half','reset','pooled','taught')


def track(w,init,stream,parameters,tick,hazard=1/24):
    mem=3*EYE[init];chan=Channel(N);pending=[];out=[];history=[];calls=0
    logit=np.zeros(N);last=np.zeros(N);s=np.zeros(N)
    deltas,rates=parameters
    for t,(key,claim,explore,age,draw,sensor,resolve) in enumerate(stream):
        if t%24==0:tick()
        if t%4==0:used=np.zeros(N,bool)
        act=policy('active',t%4,used,age,mem[R,key].argmax(1)!=claim);used|=act
        old=pending.pop(0) if t>=LAG else None
        y=resolve(old['query']) if old else np.full(N,-1)
        if old:
            if hazard and t>LAG:
                p=hazard+(1-2*hazard)/(1+np.exp(-logit))
                logit=np.log(p)-np.log1p(-p)
            logit=revise(logit,old['probs'],y)
        alpha=1/(1+np.exp(-logit))
        if hazard:alpha=.5+(alpha-.5)*(1-2*hazard)**LAG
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
        bit=age.astype(int);d=deltas[R,bit];probs=rates[R,bit]
        delta=alpha*d[:,0]+(1-alpha)*d[:,1]
        residual=delta[:,None]*EYE[prior];z=z+residual;mem[R,key]=z
        chan.ring[t%LAG,:,1]=prior;history.append(alpha)
        pending.append(dict(key=key,query=prior,x=p['x'],proposal=z,s=s,age=last,probs=probs,residual=residual))
        out.append(np.column_stack([before,mid,prior,mem.argmax(2),act,p['sel'],p['bits'],prior,y]).astype('i1'))
    return np.stack(out),np.stack(history),calls




def discover(samples):
    buf=[];counts=np.zeros(N,int)
    for logits,y,age in samples:
        rates=[]
        for bit in (0,1):
            use=(age==bit)&(y>=0);rates.append((2+((y==1)&use).sum(0))/(4+use.sum(0)))
        sign=np.where(rates[0]>=rates[1],1.,-1.);counts+=sign>0
        x=np.zeros((*y.shape,3));x[:,:,0]=sign
        buf.append((logits,y,age,x))
    data=[np.concatenate(a) for a in zip(*buf)];_,y,age,cues=data
    coef=fit(*data);pool=fit(*data,pooled=True);rates=np.empty((N,2,2));deltas=np.empty_like(rates)
    for group,sign in enumerate((1,-1)):
        for bit in (0,1):
            use=(cues[:,:,0]==sign)&(age==bit)&(y>=0)
            rates[:,bit,group]=(2+((y==1)&use).sum(0))/(4+use.sum(0))
            deltas[:,bit,group]=coef[:,bit,0]+sign*coef[:,bit,1]
    return (deltas,rates),pool,dict(labels=int((y>=0).sum()),counts=np.bincount(counts,minlength=5).tolist())


def learn(w,lessons,tick,check):
    samples=[];cost=0
    for init,stream in lessons:
        ages=[]
        def observe():
            for item in stream:
                ages.append(item[3].copy());yield item
        tr,logits,_,calls=play(w,init,observe(),np.zeros((N,3)),np.zeros((N,2,4)),'reset',tick)
        samples.append((logits[:-LAG],tr[LAG:,:,21],np.stack(ages)[:-LAG]));cost+=calls
    if check:
        blank,pool,_=discover([(z,np.full_like(y,-1),age) for z,y,age in samples])
        assert not blank[0].any() and (blank[1]==.5).all() and not pool.any()
    model,pool,meta=discover(samples);meta['calls']=cost
    return model,pool,meta


def paired(i,j):
    seed=1600+4*i+j;worlds,_=twins(seed);rng=np.random.default_rng(115600+seed)
    d,e,init=worlds['positive'];neg=worlds['negative'][0]
    first=rng.integers(24,40,N);second=rng.integers(56,72,N);start=rng.random(N)<.5
    t=np.arange(T)[:,None];k=d['keys'];offset=(d['claim']-e['current'])%4
    def moves(v):return (v[t,R,k]-v[np.maximum(0,t-1),R,k])%4
    pos,other=moves(d['truth']),moves(neg['truth'])
    for changing in (False,True):
        mode=start[None,:]^(changing&(t>=first)&(t<second));delta=np.where(mode,pos,other)
        current=d['truth'][0].copy();history=[]
        for key,shift in zip(k,delta):
            current[R,key]=(current[R,key]+shift)%4;history.append(current.copy())
        truth=np.stack(history);now=truth[t,R,k];old=truth[np.maximum(0,t-LAG),R,k]
        obs={**d,'truth':truth,'claim':(now+offset)%4}
        assert np.array_equal(moves(truth),delta) and np.array_equal(obs['claim']==now,d['valid'])
        yield obs,dict(current=now,past=old,age=e['age']),init,first,second,mode


def evaluate(i,w,tick=lambda:None,check=False):
    lessons=list(curriculum(20+i))[:4];groups={};params={}
    for g in GROUPS:
        streams=((init,feed(d,e,g,'age',DRAW)) for d,e,init,*_ in lessons)
        model,pool,meta=learn(w,streams,tick,check)
        _,other,_,taught,ref=train(w,lessons,g,tick,False)
        assert np.array_equal(other,pool) and all(meta[k]==v for k,v in ref.items())
        params[g]=dict(deltas=model[0].tolist(),rates=model[1].tolist(),pooled=pool.tolist(),taught=[a.tolist() for a in taught])
        cases={'steady':[],'switch':[]};per={c:{a:[] for a in ARMS} for c in cases}
        for j in range(4):
            previous={}
            for cond,(d,e,init,first,second,mode) in zip(cases,paired(i,j)):
                scores={};t=np.arange(T)[:,None];neutral=np.full(N,.5)
                for a in ARMS:
                    stream=feed(d,e,g,'age',DRAW)
                    if a in ('pooled','reset'):
                        tr,_,history,n=play(w,init,stream,np.zeros((N,3)),pool,'reset' if a=='reset' else 'fixed',tick)
                    elif a in ('half','taught'):
                        tr,history,n=recall(w,init,stream,taught if a=='taught' else model,neutral,tick,a!='half')
                    else:
                        tr,history,n=track(w,init,stream,model,tick,0 if a=='persist' else 1/24)
                        if check:
                            if a=='persist':rt,h,num=recall(w,init,feed(d,e,g,'age',DRAW),model,neutral,tick)
                            else:rt,h,num=track(w,init,feed(d,e,g,'age',DRAW,tr),model,tick)
                            assert np.array_equal(tr,rt) and np.array_equal(history,h) and n==num
                    if cond=='steady':previous[a]=tr
                    else:assert np.array_equal(tr[t<first],previous[a][t<first])
                    q,values=summarize(d,e,init,g,tr,history,n);right=tr[t,R,3+d['keys']]==e['current']
                    for name,at in [('out',first),('back',second)]:
                        mask=(t>=at)&(t<at+16);assert mask.sum()==16*N
                        q[name]=int(right[mask].sum())
                        if a in ('track','persist'):
                            aligned=np.where(mode,history,1-history)
                            q[name+'_confidence']=[float(aligned[at+x,R].mean()) for x in (0,4,8,15)]
                    scores[a]=q;per[cond][a].append(values)
                cases[cond].append(scores)
        diff={}
        for c,p in per.items():
            means={a:np.mean(x,axis=0) for a,x in p.items()}
            diff[c]={a:[interval(v) for v in means['track']-means[a]] for a in ARMS}
        def total(c,a,k):return sum(q[a][k] for q in cases[c])
        gain=all(diff['switch'][a][1][0]>0 for a in ('reset','pooled','persist'))
        safe=total('switch','track','damage_time')<=total('switch','reset','damage_time')
        stable=total('steady','track','correct')>=total('steady','reset','correct')
        groups[g]=dict(training=meta,cases=cases,diff=diff,gain=gain,robust=safe,stable=stable,
                       absolute=[success(q['track']) for c in cases.values() for q in c],passed=gain and safe and stable)
    return dict(groups=groups,passed=all(v['passed'] for v in groups.values())),params
