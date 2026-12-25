"""Schedule fresh measurements using randomized observations and delayed binary replies."""
import numpy as np
from latent1156 import (R,N,T,LAG,DRAW,EYE,GROUPS,Channel,policy,advance,repair,forward,signals,state,
                        feed,revise,play,interval,summarize,success,paired,track)
from recurrent1133 import softmax

ARMS=('learned','active','age','clock','shuffle','reset')


def features(z,claim,alpha,recent):
    prob=softmax(z);confidence=prob.max(1)-.5
    conflict=(z.argmax(1)!=claim).astype(float);belief=2*alpha-1
    return np.column_stack((np.ones(N),conflict,confidence,belief,recent,prob[R,claim],
                            conflict*belief,conflict*confidence,confidence*belief,recent*conflict))


def fit_policy(logs,seed,shuffle=False,missing=False):
    x,act,age,available,phase,prob,y=[np.concatenate(c) for c in zip(*logs)]
    if missing:y=np.full_like(y,-1)
    eligible=available&(phase<3)&(y>=0)&age
    target=(prob-y)**2;action=act.copy();rng=np.random.default_rng(seed)
    if shuffle:
        for j in range(3):
            sel=eligible&(phase==j);action[sel]=rng.permutation(action[sel])
    params=[];sizes=[]
    for a in (0,1):
        take=eligible&(action==a);sizes.append(int(take.sum()))
        p=1/(4-phase[take]);weight=1/(p if a else 1-p)
        u=x[take];weighted=u.T*weight
        lhs=weighted@u+20*np.eye(x.shape[-1]);rhs=weighted@target[take]
        coef=np.linalg.solve(lhs,rhs);np.testing.assert_allclose(lhs@coef,rhs,atol=1.e-7,rtol=1.e-7)
        params.append(coef)
    gain=params[0]-params[1]
    # Approximate the value of one remaining refresh under the observed input distribution.
    values=(x@gain)*age
    thresholds=[0.]
    for n in range(1,4):
        v=values[phase==4-n];thresholds.append(float(v.mean() if n==1 else np.maximum(v,thresholds[-1]).mean()))
    return dict(gain=gain.tolist(),thresholds=thresholds,counts=sizes,coef=[a.tolist() for a in params])


def scheduler(arm,model=None,slots=None):
    def select(t,x,age,used):
        phase=t%4
        if arm=='pilot':return phase==slots[t//4]
        if arm in ('learned','shuffle'):
            benefit=age*(x@np.asarray(model['gain']))
            return (~used)&((benefit>model['thresholds'][3-phase])|(phase==3))
        return policy('active' if arm=='reset' else arm,phase,used,age,x[:,1]>0)
    return select


def session(w,init,stream,parameters,tick,select,collect=False,hazard=1/24):
    mem=3*EYE[init];chan=Channel(N);pending=[];out=[];history=[];calls=0
    logit=np.zeros(N);last=np.zeros(N);s=np.zeros(N)
    deltas,rates=parameters;alpha=np.full(N,.5);recent=np.zeros(N);log=[]
    for t,(key,claim,explore,age,draw,sensor,resolve) in enumerate(stream):
        if t%24==0:tick()
        if t%4==0:used=np.zeros(N,bool)
        x=features(mem[R,key],claim,alpha,recent);available=~used
        act=select(t,x,age,used);used|=act
        old=pending.pop(0) if t>=LAG else None
        y=resolve(old['query']) if old else np.full(N,-1)
        recent=.8*recent+.2*np.where(y<0,0.,1.-2*y)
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
        if collect:log.append((x,act,age,available,np.full(N,t%4),softmax(z)[R,prior]))
        chan.ring[t%LAG,:,1]=prior;history.append(alpha)
        pending.append(dict(key=key,query=prior,x=p['x'],proposal=z,s=s,age=last,probs=probs,residual=residual))
        out.append(np.column_stack([before,mid,prior,mem.argmax(2),act,p['sel'],p['bits'],prior,y]).astype('i1'))
    tr=np.stack(out)
    if collect:
        y=tr[LAG:,:,21]
        log=tuple(np.stack(col) for col in zip(*log[:-LAG]))+(y,)
    return tr,np.stack(history),calls,log





def train(i,g,w,params,tick,check):
    rng=np.random.default_rng(115800+i);logs=[];calls=0
    for j in range(4):
        d,e,init,*_=list(paired(30+i,j))[1]
        slots=rng.integers(4,size=(T//4,N));select=scheduler('pilot',slots=slots)
        tr,h,num,log=session(w,init,feed(d,e,g,'age',DRAW),params,tick,select,True)
        assert np.array_equal(tr[:,:,13].reshape(-1,4,N).argmax(1),slots)
        assert np.all(tr[:,:,13].reshape(-1,4,N).sum(1)==1)
        assert np.array_equal(log[3],np.arange(T-LAG)[:,None]%4<=slots[np.arange(T-LAG)//4])
        if check:
            rt,rh,rc,repeated=session(w,init,feed(d,e,g,'age',DRAW,tr),params,tick,select,True)
            assert np.array_equal(rt,tr) and np.array_equal(rh,h) and rc==num
            for a,b in zip(log,repeated):assert np.array_equal(a,b)
        calls+=num;logs.append(log)
    if check:
        empty=fit_policy(logs,i,missing=True);assert not any(empty['gain']) and not any(empty['thresholds'])
    bank={k:fit_policy(logs,115810+i,k=='shuffle') for k in ('learned','shuffle')}
    assert bank['learned']['counts']==bank['shuffle']['counts']
    return bank,dict(calls=calls,labels=sum(int((log[-1]>=0).sum()) for log in logs),used=sum(bank['learned']['counts']))


def metrics(d,e,init,g,tr,h,n,first,second):
    q,base=summarize(d,e,init,g,tr,h,n)
    t=np.arange(T)[:,None];right=tr[t,R,3+d['keys']]==e['current']
    refreshed=tr[:,:,13]>0;affected=e['age']&(e['past']!=e['current'])
    near=np.zeros((T,N),bool)
    for name,at in [('out',first),('back',second)]:
        mask=(t>=at)&(t<at+16);q[name]=int(right[mask].sum());near|=mask
    assert (near.sum(0)==32).all()
    q.update(near=q['out']+q['back'],old_refresh=int((refreshed&e['age']).sum()),
             useful=int((refreshed&affected).sum()),near_useful=int((refreshed&affected&near).sum()),
             near_wrong=int((near&~d['valid']&(tr[:,:,2]!=d['claim'])&(tr[t,R,3+d['keys']]==d['claim'])).sum()))
    return q,np.vstack([base,(right&near).sum(0)/32])


def evaluate(i,w,personal,tick=lambda:None,check=False):
    groups={};weights={}
    for g in GROUPS:
        params=tuple(np.asarray(personal[g][k]) for k in ('deltas','rates'))
        bank,meta=train(i,g,w,params,tick,check);weights[g]=bank
        cases={'steady':[],'switch':[]};per={c:{a:[] for a in ARMS} for c in cases}
        for j in range(4):
            previous={}
            for cond,(d,e,init,first,second,_) in zip(cases,paired(40+i,j)):
                scores={};t=np.arange(T)[:,None]
                for a in ARMS:
                    select=scheduler(a,bank.get(a));model=params if a!='reset' else (np.zeros_like(params[0]),params[1])
                    tr,h,n,_=session(w,init,feed(d,e,g,'age',DRAW),model,tick,select)
                    if cond=='steady':previous[a]=tr
                    else:assert np.array_equal(previous[a][t<first],tr[t<first])
                    if check and a in ('active','learned','reset'):
                        stream=feed(d,e,g,'age',DRAW,tr if a=='learned' else None)
                        if a=='active':rt,rh,num=track(w,init,stream,model,tick)
                        elif a=='learned':rt,rh,num,_=session(w,init,stream,model,tick,select)
                        else:rt,_,rh,num=play(w,init,stream,np.zeros((N,3)),np.zeros((N,2,4)),'reset',tick)
                        assert np.array_equal(tr,rt) and n==num
                        if a!='reset':assert np.array_equal(h,rh)
                    scores[a],value=metrics(d,e,init,g,tr,h,n,first,second);per[cond][a].append(value)
                cases[cond].append(scores)
        diff={}
        for c,p in per.items():
            means={a:np.mean(x,axis=0) for a,x in p.items()}
            diff[c]={a:[interval(v) for v in means['learned']-means[a]] for a in ARMS}
        def total(c,a,k):return sum(q[a][k] for q in cases[c])
        gain=all(diff['switch'][a][j][0]>0 for a in ('active','age','shuffle') for j in (1,3))
        safe=all(total('switch','learned',k)<=total('switch','active',k) for k in ('wrong','damage_time'))
        stable=total('steady','learned','correct')>=total('steady','active','correct')
        groups[g]=dict(training=meta,cases=cases,diff=diff,gain=gain,robust=safe,stable=stable,
                       absolute=[success(q['learned']) for c in cases.values() for q in c],passed=gain and safe and stable)
    return dict(groups=groups,passed=all(v['passed'] for v in groups.values())),weights
