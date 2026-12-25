"""Counterfactual twins hold the full age sequence fixed across opposite associations."""
import numpy as np
from context1148 import state,signals,forward,Channel,policy,repair,advance,EYE,LAG,T,N,GROUPS,worlds,feed,assess,interval,run

def carry(w,kind,init,stream,start,tick=lambda:None):
    n=len(init);r=np.arange(n);mem=3*EYE[init];chan=Channel(n);pending=[];out=[];effort=0
    s=start.copy();last=np.zeros(n);history=[]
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



def twins(i):
    d,e,init=worlds(i);rng=np.random.default_rng(114900+i)
    age=rng.random((T,N))<.3;age[0]=False;u=rng.random((T,N));change=rng.integers(1,4,size=(T,N));r=np.arange(N);t=np.arange(T)[:,None]
    offset=(d['claim']-e['current'])%4;result={};rates={}
    for name,expired,fresh in [('positive',.75,1/28),('negative',0.,5/14)]:
        moved=u<np.where(age,expired,fresh);moved[0]=False
        v=d['truth'][0].copy();history=[]
        for j,k in enumerate(d['keys']):
            v[r,k]=(v[r,k]+change[j]*moved[j])%4;history.append(v.copy())
        truth=np.stack(history);now=truth[t,r,d['keys']];past=truth[np.maximum(0,t-3),r,d['keys']]
        env=dict(current=now,past=past,age=age);obs={**d,'truth':truth,'claim':(now+offset)%4}
        assert np.array_equal(obs['claim']==now,obs['valid'])
        assert np.array_equal(now!=truth[np.maximum(0,t-1),r,d['keys']],moved)
        result[name]=(obs,env,init.copy());rates[name]=dict(changed=int(moved.sum()),delayed=int(age.sum()),both=int((age&moved).sum()))
    return result,rates


def evaluate(i,bank,tick=lambda:None,check=False):
    donors,dr=twins(800+i);recipients,rr=twins(900+i);draw=np.zeros((T,N),int);groups={};passes=True;absolute=True
    for g in GROUPS:
        out={};starts={};early={}
        for kind in ('context','frequency'):
            starts[kind]={}
            for name,(d,e,init) in donors.items():
                _,_,h=run(bank[kind],kind,init,feed(d,e,g,'age',draw),tick);starts[kind][name]=h[-1].copy()
        np.testing.assert_array_equal(starts['frequency']['positive'],starts['frequency']['negative'])
        for name,(d,e,init) in recipients.items():
            other='negative' if name=='positive' else 'positive';scores={};early[name]={};freq=None
            for arm in ('same','opposite','zero','frequency_same','frequency_opposite'):
                kind='frequency' if arm.startswith('frequency') else 'context';w=bank[kind]
                start=np.zeros(N) if arm=='zero' else starts[kind][other if arm.endswith('opposite') else name]
                tr,num,h=carry(w,kind,init,feed(d,e,g,'age',draw),start,tick)
                if arm=='frequency_same':freq=tr
                if arm=='frequency_opposite':np.testing.assert_array_equal(tr,freq)
                if check and arm in ('same','zero'):
                    if arm=='zero':ref,n,h0=run(w,kind,init,feed(d,e,g,'age',draw),tick)
                    else:ref,n,h0=carry(w,kind,init,feed(d,e,g,'age',draw,tr),start,tick)
                    assert num==n;np.testing.assert_array_equal(ref,tr);np.testing.assert_array_equal(h0,h)
                q,_=assess(d,e,init,'age',g,tr,num);q['calls']=q.pop('pairs')
                ans=tr[:,:,3:13];correct=ans==d['truth'];right=correct[np.arange(T)[:,None],np.arange(N),d['keys']]
                early[name][arm]=right[1:17].mean(0)
                q.update(start=float(start.mean()),first=float(right[1:17].mean()),early_memory=float(correct[1:17].mean()),
                         middle=float(right[17:49].mean()),tail=float(right[49:].mean()),end=float(h[-1].mean()))
                scores[arm]=q
            for arm,q in scores.items():q['diff']=interval(early[name]['same']-early[name][arm])
            q=scores['same'];ok=q['late']>.9 and q['hit']>.6*q['affected'] and q['wrong']<=.05*q['negative'] and q['miss']<=.1*q['need']
            good=min(scores[k]['diff'][0] for k in ('zero','opposite'))>0;passes=passes and good;absolute=absolute and ok
            out[name]=dict(arms=scores,passed=bool(good),absolute=bool(ok))
        paired={k:interval(sum(a['same']-a[k] for a in early.values())/2) for k in ('zero','opposite')}
        passes=passes and min(x[0] for x in paired.values())>0
        groups[g]=dict(conditions=out,paired=paired)
    return dict(groups=groups,donor=dr,recipient=rr,passed=bool(passes),absolute=bool(absolute))
