"""Choose between two learned environments using only past replies."""
import numpy as np
from cue1154 import (R,N,T,LAG,DRAW,EYE,GROUPS,Channel,policy,advance,repair,forward,signals,state,
                     curriculum,feed,revise,play,fit,interval,summarize,success,carry)

ARMS=('match','invert','blind','shuffle','static','previous','prev_bad','reset','pooled')


def recall(w,init,stream,parameters,prior,tick,update=True):
    mem=3*EYE[init];chan=Channel(N);pending=[];out=[];history=[];calls=0
    logit=np.log(prior/(1-prior));last=np.zeros(N);s=np.zeros(N)
    deltas,rates=parameters
    for t,(key,claim,explore,age,draw,sensor,resolve) in enumerate(stream):
        if t%24==0:tick()
        if t%4==0:used=np.zeros(N,bool)
        act=policy('active',t%4,used,age,mem[R,key].argmax(1)!=claim);used|=act
        old=pending.pop(0) if t>=LAG else None
        y=resolve(old['query']) if old else np.full(N,-1)
        if old and update:logit=revise(logit,old['probs'],y)
        alpha=1/(1+np.exp(-logit))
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



def train(w,lessons,g,tick,check):
    buf=[];cost=0
    for d,e,init,cue,*_ in lessons:
        tr,logits,_,calls=play(w,init,feed(d,e,g,'age',DRAW),cue,np.zeros((N,2,4)),'reset',tick);cost+=calls
        if check:
            ref,n,_=carry(w,'context',init,feed(d,e,g,'age',DRAW),np.zeros(N),tick)
            assert n==calls and np.array_equal(ref,tr)
        buf.append((logits[:-LAG],tr[LAG:,:,21],e['age'][:-LAG],np.broadcast_to(cue,(T-LAG,N,3))))
    data=[np.concatenate(a) for a in zip(*buf)];_,y,age,cues=data
    coef=fit(*data);pool=fit(*data,pooled=True)
    axis=np.abs(coef[:,0,1:]-coef[:,1,1:]).argmax(1)
    chosen=cues[:,R,axis]
    rates=np.empty((N,2,2));deltas=np.empty_like(rates)
    for group,sign in enumerate((1,-1)):
        for bit in (0,1):
            use=(chosen==sign)&(age==bit)&(y>=0)
            rates[:,bit,group]=(2+((y==1)&use).sum(0))/(4+use.sum(0))
            deltas[:,bit,group]=coef[:,bit,0]+sign*coef[R,bit,1+axis]
    return coef,pool,axis,(deltas,rates),dict(calls=cost,labels=int((y>=0).sum()))


def initial(axis,display):
    if display is None:return np.full(N,.5)
    return .5+.25*display[R,axis]


def evaluate(i,w,tick=lambda:None,check=False):
    worlds=list(curriculum(i+10));groups={};params={}
    for g in GROUPS:
        coef,pool,axis,model,meta=train(w,worlds[:4],g,tick,check)
        params[g]=dict(cue=coef.tolist(),pooled=pool.tolist(),selector=axis.tolist(),deltas=model[0].tolist(),rates=model[1].tolist())
        meta.update(axis=int((axis==worlds[0][-2]).sum()))
        cases=[];per={a:[] for a in ARMS}
        for j,(d,e,init,cue,(shuffle,invert),_,_) in enumerate(worlds[4:]):
            scores={}
            for a in ARMS:
                x=shuffle if a=='shuffle' else invert if a in ('invert','prev_bad') else cue
                stream=feed(d,e,g,'age',DRAW)
                if a in ('previous','prev_bad','reset','pooled'):
                    mode='reset' if a=='reset' else 'fixed' if a=='pooled' else 'gated'
                    tr,_,history,n=play(w,init,stream,x,pool if a=='pooled' else coef,mode,tick)
                    if check and a=='reset':
                        ref,num,_=carry(w,'context',init,feed(d,e,g,'age',DRAW),np.zeros(N),tick)
                        assert np.array_equal(ref,tr) and n==num
                else:
                    prior=initial(axis,None if a=='blind' else x)
                    tr,history,n=recall(w,init,stream,model,prior,tick,a!='static')
                    assert np.allclose(history[:3],prior,atol=1.e-12,rtol=0.)
                    if check and a in ('match','invert','blind'):
                        rt,h,count=recall(w,init,feed(d,e,g,'age',DRAW,tr),model,prior,tick)
                        assert np.array_equal(tr,rt) and np.array_equal(h,history) and count==n
                        if j==0:
                            def missing():
                                for step in feed(d,e,g,'age',DRAW):yield (*step[:-1],lambda q:np.full(N,-1))
                            assert np.allclose(recall(w,init,missing(),model,prior,tick)[1],prior,atol=1.e-12,rtol=0.)
                        if a=='blind':
                            rt,h,count=recall(w,init,feed(d,e,g,'age',DRAW),model,initial(axis,None),tick)
                            assert np.array_equal(rt,tr) and np.array_equal(h,history) and n==count
                    # Retrospective diagnostic only. The learner never receives the clean cue in the blind arm.
                    history=np.where(cue[R,axis]>0,history,1-history)
                q,values=summarize(d,e,init,g,tr,history,n)
                right=tr[np.arange(T)[:,None],R,3+d['keys']]==e['current']
                q.update(last48=int(right[48:].sum()),first48=int(right[:48].sum()),yes=int((tr[:,:,21]==1).sum()))
                scores[a]=q;per[a].append(values)
            cases.append(scores)
        means={a:np.mean(x,axis=0) for a,x in per.items()}
        diff={a+'_'+b:[interval(v) for v in means[a]-means[b]] for a,b in (('match','reset'),('match','previous'),('invert','reset'),('invert','prev_bad'),('blind','reset'),('blind','pooled'),('match','blind'),('match','static'))}
        def total(a,key):return sum(q[a][key] for q in cases)
        gain=all(diff[k][1][0]>0 for k in ('match_reset','match_previous','invert_reset','invert_prev_bad'))
        safe=total('invert','damage_time')<=total('reset','damage_time')
        blind=all(diff[k][1][0]>0 for k in ('blind_reset','blind_pooled'))
        groups[g]=dict(training=meta,cases=cases,diff=diff,gain=gain,robust=safe,blind=blind,absolute=[success(q['match']) for q in cases],passed=gain and safe)
    return dict(groups=groups,passed=all(v['passed'] for v in groups.values())),params
