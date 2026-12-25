"""Use delayed answers to compare an inherited state with a fresh state on one memory."""
import numpy as np
from carry1149 import twins,carry,run,feed,forward,signals,state,Channel,policy,advance,repair,assess,interval,EYE,N,T,LAG,GROUPS
from recurrent1133 import softmax

ARMS=('adaptive','winner','half','inherit','reset')


def revise(logit,probs,y):
    likelihood=np.where(y[:,None]==1,probs,1-probs)
    delta=np.log(np.maximum(1.e-12,likelihood[:,0]))-np.log(np.maximum(1.e-12,likelihood[:,1]))
    return np.clip(logit+np.where(y<0,0.,delta),-6.,6.)


def combine(arm,logit,kept,fresh):
    if arm=='adaptive':alpha=1/(1+np.exp(-logit))
    elif arm=='winner':alpha=.5+.5*np.sign(logit)
    else:alpha=np.full_like(logit,{'inherit':1.,'reset':0.,'half':.5}[arm])
    return alpha*kept+(1-alpha)*fresh,alpha


def forecast(w,x,prior,query,kept,fresh,s):
    r=np.arange(len(query));probs=np.column_stack([softmax(forward(w,x,prior,h)[0])[r,query] for h in (kept,fresh)])
    return forward(w,x,prior,s)[0],probs


def trial(w,arm,init,stream,start,tick=lambda:None):
    n=len(init);r=np.arange(n);mem=3*EYE[init];chan=Channel(n);pending=[];out=[];effort=0
    kept=start.copy();fresh=np.zeros(n);last=np.zeros(n);logit=np.zeros(n);history=[]
    for t,(key,claim,explore,age,draw,sensor,resolve) in enumerate(stream):
        if t%24==0:tick()
        if t%4==0:used=np.zeros(n,bool)
        act=policy('active',t%4,used,age,mem[r,key].argmax(1)!=claim);used|=act
        old=pending.pop(0) if t>=LAG else None
        y=resolve(old['query']) if old else np.full(n,-1)
        if old:logit=revise(logit,old['probs'],y)
        u=signals(last,old['age'] if old else last,y,'context');last=2.*age-1
        kept=state(w,kept,u)[0];fresh=state(w,fresh,u)[0];s,alpha=combine(arm,logit,kept,fresh);history.append(alpha)
        p=advance(chan,t,key,claim,y,explore,age,act,lambda sel:sensor(act,sel));past=p['past'];before=mem[r,past].argmax(1)
        if old:
            assert (old['key']==past).all() and (old['query']==p['msg']).all()
            live=y>=0;idx=r[live];mem[idx,past[live]]=repair(old['proposal'][live],old['query'][live],y[live])[0]
            for h in pending:
                take=live&(h['key']==past);idx=r[take]
                if not len(idx):continue
                proposal=forward(w,h['x'][take],mem[idx,past[take]],h['s'][take])[0]
                h['proposal'][take]=proposal;mem[idx,past[take]]=proposal;effort+=len(idx)
        mid=mem[r,past].argmax(1);prior=mem[r,key].argmax(1);query=prior
        z,probs=forecast(w,p['x'],mem[r,key],query,kept,fresh,s);mem[r,key]=z;effort+=3*n
        chan.ring[t%LAG,:,1]=query
        pending.append(dict(key=key,query=query,x=p['x'],proposal=z,s=s,age=last,probs=probs))
        out.append(np.column_stack([before,mid,prior,mem.argmax(2),act,p['sel'],p['bits'],query,y]).astype('i1'))
    return np.stack(out),effort,np.stack(history)


def evaluate(i,bank,tick=lambda:None,check=False):
    donors,_=twins(1000+i);recipients,_=twins(1100+i);draw=np.zeros((T,N),int);w=bank['context']
    pick=np.random.default_rng(115100+i).permutation(N)<N//2;groups={};passed=True
    for g in GROUPS:
        hs=[]
        for name in ('positive','negative'):
            d,e,init=donors[name];hs.append(run(w,'context',init,feed(d,e,g,'age',draw),tick)[2][-1])
        start=np.where(pick,hs[0],hs[1]);scores={};means={};absolute=[]
        for arm in ARMS:
            answers=[];weights=[];calls=0
            for name in ('positive','negative'):
                d,e,init=recipients[name];tr,num,a=trial(w,arm,init,feed(d,e,g,'age',draw),start,tick);calls+=num
                assert np.all(tr[:,:,13].reshape(-1,4,N).sum(1)==1)
                if check and arm in ('inherit','reset'):
                    ref,n,_=carry(w,'context',init,feed(d,e,g,'age',draw),start if arm=='inherit' else np.zeros(N),tick)
                    np.testing.assert_array_equal(ref,tr);assert n+2*N*T==num
                if check and arm=='adaptive':
                    replay,n,log=trial(w,arm,init,feed(d,e,g,'age',draw,tr),start,tick)
                    np.testing.assert_array_equal(tr,replay);np.testing.assert_array_equal(a,log);assert n==num
                    def missing():
                        for step in feed(d,e,g,'age',draw):yield (*step[:-1],lambda q:np.full(len(q),-1))
                    assert (trial(w,arm,init,missing(),start,tick)[2]==.5).all()
                answers.append(tr);weights.append(a)
            parts={};per=[]
            for label,sel in [('same',pick),('opposite',~pick)]:
                tr=np.where(sel[None,:,None],answers[0],answers[1]);a=np.where(sel[None,:],weights[0],weights[1])
                def paired(k,idx):
                    x,y=[recipients[b][idx][k] for b in ('positive','negative')]
                    return np.where(sel.reshape((1,N)+(1,)*(x.ndim-2)),x,y)
                d={k:paired(k,0) for k in ('keys','truth','valid','sparse','claim')};e={k:paired(k,1) for k in ('age','current','past')}
                q,acc=assess(d,e,init,'age',g,tr,0);q.pop('pairs')
                right=tr[np.arange(T)[:,None],np.arange(N),3+d['keys']]==e['current']
                q.update(early=int(right[1:17].sum()),correct=int(right.sum()),weight16=float(a[16].mean()),weight95=float(a[-1].mean()),withdraw16=int((a[16]<.5).sum()))
                parts[label]=q;per.append(np.stack([right[1:17].mean(0),right.mean(0),acc]))
                if arm=='adaptive':absolute.append(q['late']>.9 and q['hit']>.6*q['affected'] and q['wrong']<=.05*q['negative'] and q['miss']<=.1*q['need'])
            scores[arm]=dict(parts=parts,calls=calls);means[arm]=sum(per)/2
        for arm,q in scores.items():q['diff']=[interval(col) for col in means['adaptive']-means[arm]]
        ok=min(scores[arm]['diff'][j][0] for arm in ('reset','inherit','half') for j in (0,1))>0 and scores['adaptive']['parts']['opposite']['damage_time']<=scores['reset']['parts']['opposite']['damage_time']
        groups[g]=dict(arms=scores,passed=bool(ok),absolute=absolute);passed=passed and ok
    return dict(groups=groups,passed=bool(passed))
