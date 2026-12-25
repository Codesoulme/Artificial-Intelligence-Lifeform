"""Differentiable environment state shared by all locations of one learner."""
import numpy as np
from temporal import softmax,repair,EYE
from learn1147 import worlds,feed,single,advance,Channel,policy,assess,interval,CASES,GROUPS,N,T,LAG

KINDS=('context','frequency','association','zero')


def signals(previous,delayed,y,kind):
    observed=y>=0;sign=np.where(observed,1.-2*y,0.)
    a=np.column_stack((previous,observed,sign,sign*delayed))
    if kind in ('association','zero'):a[:,0]=0
    if kind in ('frequency','zero'):a[:,1:]=0
    return a


def state(w,before,u):
    inputs=np.column_stack((before,u))
    return np.tanh(inputs@w['r']),inputs


def forward(w,x,old,s):
    p=softmax(old);age=2*x[:,:,8]-1
    c=np.broadcast_to(s[:,None],age.shape)
    u=np.concatenate([x,c[:,:,None],(age*c)[:,:,None],p[:,:,None]-.25],2).reshape(-1,13)
    h=np.tanh(u@w['a']);z=5*np.tanh((h@w['b']).reshape(len(old),4)/5)
    return z,(p,u,h,age)


def loss(w,episodes,init,kind,grad=True):
    n=len(init);r=np.arange(n);mem=3*EYE[init];tape=[];total=0.;count=0;s=np.zeros(n)
    for e in episodes:
        key=e['key'];msg=e['query'];past=e['past'];y=e['target']
        mem[r,past],mask=repair(mem[r,past],e['msg'],e['apply'])
        s,inputs=state(w,s,e[kind]);z,cache=forward(w,e['x'],mem[r,key],s);mem[r,key]=z
        prob=softmax(z);p=prob[r,msg];take=y>=0
        total-=np.log(np.where(y==1,p,1-p)[take]).sum();count+=int(take.sum())
        if grad:
            dz=(EYE[msg]-prob)*np.where(take,(p-y)/(1-p),0)[:,None]
            tape.append((cache,z,dz,key,past,mask,s,inputs))
    if not grad:return total/count
    adj=np.zeros_like(mem);ds=np.zeros(n);dw={k:np.zeros_like(v) for k,v in w.items()}
    for (p,u,h,age),z,dz,key,past,mask,s,inputs in reversed(tape):
        dv=((dz+adj[r,key])*(1-(z/5)**2)).ravel()
        dw['b']+=dv@h;dh=dv[:,None]*w['b']*(1-h*h);dw['a']+=u.T@dh
        dp,dc,dx=(dh@w['a'][[-1,-3,-2]].T).reshape(n,4,3).transpose(2,0,1)
        adj[r,key]=p*(dp-(dp*p).sum(1,keepdims=True));adj[r,past]*=mask
        db=(ds+(dc+age*dx).sum(1))*(1-s*s);dw['r']+=inputs.T@db;ds=db*w['r'][0]
    return total/count,{k:v/count for k,v in dw.items()}


def curriculum(i,teacher,tick):
    episodes=[];starts=[]
    for j in range(3):
        tick();d,e,init=worlds(600+3*i+j);starts.append(init);rng=np.random.default_rng(114800+3*i+j)
        kind=rng.permutation(N)%8;complete=(kind<4)
        previous=d['truth'][np.maximum(0,np.arange(T)[:,None]-1),np.arange(N),d['keys']]
        matched=(previous==e['current'])&(rng.random((T,N))<.4)
        e['train']=np.choose(kind%4,[e['on_change'],e['reverse'],e['delay'],matched]);d['sparse']=d['sparse']|complete
        draw=rng.integers(4,size=(T,N));tr,_=single(teacher,'prior',init,feed(d,e,'sparse','train',draw),tick=tick)
        chan=Channel(N);part=[];last=np.zeros(N)
        for t,(key,claim,explore,age,rand,sensor,resolve) in enumerate(feed(d,e,'sparse','train',draw,tr)):
            y=resolve(part[t-3]['query']) if t>=3 else np.full(N,-1)
            act=tr[t,:,13].astype(bool);query=tr[t,:,20].astype(int)
            p=advance(chan,t,key,claim,y,explore,age,act,lambda sel:sensor(act,sel))
            chan.ring[t%3,:,1]=query;p['query']=query;p['target']=np.full(N,-1);p['age']=2.*age-1
            if t>=3:part[t-3]['target']=y.copy()
            for name in KINDS:p[name]=signals(last,part[t-3]['age'] if t>=3 else last,y,name)
            last=p['age'];part.append(p)
        episodes.append(part)
    return [{k:np.concatenate([a[t][k] for a in episodes]) for k in episodes[0][t]} for t in range(T)],np.concatenate(starts)


def train(i,teacher,tick=lambda:None):
    data,init=curriculum(i,teacher,tick);bank={};meta={}
    for kind in KINDS:
        rng=np.random.default_rng(114850+i)
        w=dict(a=rng.normal(0,.22,(13,12)),b=rng.normal(0,.15,12),r=np.array([.85,.12,.01,.02,.1]))
        m={k:np.zeros_like(v) for k,v in w.items()};v={k:b.copy() for k,b in m.items()}
        initial,g=loss(w,data,init,kind);errs=[]
        for mode in ('joint','state'):
            direction={k:rng.normal(size=b.shape)*int(mode=='joint' or k=='r') for k,b in w.items()}
            def f(s):return loss({k:b+s*direction[k] for k,b in w.items()},data,init,kind,False)
            eps=1.e-5;err=abs((f(eps)-f(-eps))/(2*eps)-sum((g[k]*direction[k]).sum() for k in w));assert err<1.e-6;errs.append(float(err))
        for j in range(1,81):
            tick();_,g=loss(w,data,init,kind)
            for k in w:
                m[k]=.9*m[k]+.1*g[k];v[k]=.999*v[k]+.001*g[k]**2
                w[k]-=(.01 if k=='r' else .035)*(m[k]/(1-.9**j))/(np.sqrt(v[k]/(1-.999**j))+1.e-8)
        bank[kind]=w;meta[kind]=dict(initial=float(initial),final=float(f(0)),gradient=errs,recurrent=w['r'].tolist(),params=sum(b.size for b in w.values()),labels=int(sum((e['target']>=0).sum() for e in data)))
    return bank,meta


def run(w,kind,init,stream,tick=lambda:None):
    n=len(init);r=np.arange(n);mem=3*EYE[init];chan=Channel(n);pending=[];out=[];effort=0
    s=np.zeros(n);last=np.zeros(n);history=[]
    for t,(key,claim,explore,age,draw,sensor,resolve) in enumerate(stream):
        if t%24==0:tick()
        if t%4==0:used=np.zeros(n,bool)
        act=policy('active',t%4,used,age,mem[r,key].argmax(1)!=claim);used|=act
        old=pending.pop(0) if t>=LAG else None
        y=resolve(old['query']) if old else np.full(n,-1)
        u=signals(last,old['age'] if old else last,y,kind);s,_=state(w,s,u);last=2.*age-1;history.append(s)
        p=advance(chan,t,key,claim,y,explore,age,act,lambda sel:sensor(act,sel));past=p['past'];before=mem[r,past].argmax(1)
        if old:
            assert (old['key']==past).all() and (old['query']==p['msg']).all()
            live=y>=0;idx=r[live];mem[idx,past[live]]=repair(old['proposal'][live],old['query'][live],y[live])[0]
            for h in pending:
                take=live&(h['key']==past);idx=r[take]
                if not len(idx):continue
                proposal=forward(w,h['x'][take],mem[idx,past[take]],h['s'][take])[0]
                h['proposal'][take]=proposal;mem[idx,past[take]]=proposal;effort+=len(idx)
        mid=mem[r,past].argmax(1);prior=mem[r,key].argmax(1)
        z=forward(w,p['x'],mem[r,key],s)[0];mem[r,key]=z;effort+=n
        query=prior;chan.ring[t%LAG,:,1]=query
        pending.append(dict(key=key,query=query,x=p['x'],proposal=z,s=s,age=last))
        out.append(np.column_stack([before,mid,prior,mem.argmax(2),act,p['sel'],p['bits'],query,y]).astype('i1'))
    return np.stack(out),effort,np.stack(history)


def evaluate(i,bank,old,tick=lambda:None,check=False):
    d,e,init=worlds(700+i);draw=np.zeros((T,N),int);groups={};passed=True
    for g in GROUPS:
        groups[g]={}
        for c in CASES:
            scores={};acc={}
            for arm in KINDS+('mix','linear'):
                stream=feed(d,e,g,c,draw)
                if arm in KINDS:
                    tr,num,h=run(bank[arm],arm,init,stream,tick)
                    if arm=='zero':assert not h.any()
                    if check and arm=='context':
                        again,amount,hh=run(bank[arm],arm,init,feed(d,e,g,c,draw,tr),tick)
                        np.testing.assert_array_equal(again,tr);np.testing.assert_array_equal(hh,h);assert num==amount
                        perm=np.r_[0,np.arange(N-1,0,-1)]
                        other={k:v.copy() for k,v in d.items()}
                        for k in ('keys','claim','votes','valid','sparse','explore'):other[k]=d[k][:,perm]
                        env={k:e[k][:,perm] for k in ('current','past',c)}
                        reordered,_,state2=run(bank[arm],arm,init[perm],feed(other,env,g,c,draw),tick)
                        np.testing.assert_array_equal(tr[:,perm],reordered);np.testing.assert_allclose(h[:,perm],state2,atol=1e-12)
                else:tr,num=single(old[arm],'prior',init,stream,tick=tick)
                score,acc[arm]=assess(d,e,init,c,g,tr,num);score['calls']=score.pop('pairs')
                if arm in KINDS:score['state']=[float(h[b:b+32].mean()) for b in (0,32,64)]
                scores[arm]=score
            for arm,q in scores.items():q['diff']=interval(acc['context']-acc[arm])
            q=scores['context'];ok=q['late']>.9 and q['hit']>.6*q['affected'] and q['wrong']<=.05*q['negative'] and q['miss']<=.1*q['need'] and min(scores[k]['diff'][0] for k in ('zero','frequency','linear'))>0
            groups[g][c]=dict(arms=scores,passed=bool(ok));passed=passed and ok
    return dict(groups=groups,passed=bool(passed))
