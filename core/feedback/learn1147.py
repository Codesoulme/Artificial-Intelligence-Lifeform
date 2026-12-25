"""Supervise candidate probabilities by delayed answers to chosen binary questions."""
import numpy as np
from query1146 import Channel,advance,policy,repair,EYE,worlds,CASES,GROUPS,N,T,LAG,interval,assess,feed,choose,run
from temporal import initialize,model,learn_loss,softmax

TRAIN=('claim','random','mix','linear')
ARMS={'mix':('mix','prior'),'claim':('claim','prior'),'random':('random','prior'),'linear':('linear','prior'),
      'ask_claim':('mix','claim'),'ask_top':('mix','top'),'skip':('mix','prior'),'dual':('dual','prior')}


def curriculum(i,kind):
    episodes=[];initial=[]
    for j,(g,c) in enumerate([('full','on_change'),('sparse','reverse'),('full','delay')]):
        d,e,init=worlds(400+3*i+j);initial.append(init);chan=Channel(N)
        rng=np.random.default_rng(114700+3*i+j);draw=rng.integers(4,size=(T,N));coin=rng.random((T,N))<.5
        rows=[]
        for t,(key,claim,explore,age,rand,sensor,resolve) in enumerate(feed(d,e,g,c,draw)):
            query=claim if kind=='claim' else rand if kind=='random' else np.where(coin[t],claim,rand)
            act=e['random_slot'][t//4]==t%4
            y=resolve(rows[t-LAG]['claim']) if t>=LAG else np.full(N,-1)
            p=advance(chan,t,key,claim,y,explore,age,act,lambda sel:sensor(act,sel))
            assert np.array_equal(p['x'][:,:,1],EYE[claim])
            # 'claim' in learn_loss means the index supervised. The encoded input still uses the actual message.
            p['claim']=query;chan.ring[t%LAG,:,1]=query
            if t>=LAG:
                assert np.array_equal(p['msg'],rows[t-LAG]['claim'])
                rows[t-LAG]['target']=y.copy()
            p['target']=np.full(N,-1);rows.append(p)
        for t,row in enumerate(rows):
            mask=t+LAG<T if g=='full' else (t+LAG<T)&d['sparse'][t]
            assert np.array_equal(row['target'],np.where(mask,row['claim']==e['current'][t],-1))
        episodes.append(rows)
    return [{k:np.concatenate([h[t][k] for h in episodes]) for k in episodes[0][t]} for t in range(T)],np.concatenate(initial)


def explicit_loss(data,init,w):
    mem=3*EYE[init];r=np.arange(len(init));loss=[]
    for a in data:
        key=a['key'];old=a['past'];mem[r,old]=repair(mem[r,old],a['msg'],a['apply'])[0]
        z=model(w,a['x'],mem[r,key])[0];mem[r,key]=z
        prob=softmax(z)[r,a['claim']];valid=a['target'];take=valid>=0
        loss.extend(-np.log(np.where(valid==1,prob,1-prob)[take]))
    return float(np.mean(loss))


def train(i,tick=lambda:None):
    bank={};meta={};schedule=None
    for arm in TRAIN:
        tick()
        if arm!='linear':data,init=curriculum(i,arm)
        present=np.stack([e['target']>=0 for e in data])
        if schedule is None:schedule=present
        else:np.testing.assert_array_equal(schedule,present)
        w=initialize(114730+i,arm=='linear');rng=np.random.default_rng(114760+i)
        m={k:np.zeros_like(v) for k,v in w.items()};v={k:b.copy() for k,b in m.items()}
        direction={k:rng.normal(size=b.shape) for k,b in w.items()}
        def f(s):return learn_loss({k:b+s*direction[k] for k,b in w.items()},data,init,False)
        eps=1.e-5;initial,g=learn_loss(w,data,init)
        err=abs((f(eps)-f(-eps))/(2*eps)-sum((g[k]*direction[k]).sum() for k in w));assert err<1.e-6
        for j in range(1,81):
            tick();_,g=learn_loss(w,data,init)
            for k in w:
                m[k]=.9*m[k]+.1*g[k];v[k]=.999*v[k]+.001*g[k]**2
                w[k]-=.035*(m[k]/(1-.9**j))/(np.sqrt(v[k]/(1-.999**j))+1.e-8)
        final=float(f(0));assert abs(final-explicit_loss(data,init,w))<1.e-10
        bank[arm]=w;meta[arm]=dict(labels=int(present.sum()),positive=int(sum((e['target']==1).sum() for e in data)),
            initial=float(initial),final=final,gradient=float(err),params=sum(v.size for v in w.values()))
    return bank,meta


def single(w,ask,init,stream,skip=False,tick=lambda:None):
    n=len(init);r=np.arange(n);mem=3*EYE[init];chan=Channel(n);pending=[];out=[];effort=0
    for t,(key,claim,explore,age,draw,sensor,resolve) in enumerate(stream):
        if t%24==0:tick()
        if t%4==0:used=np.zeros(n,bool)
        act=policy('active',t%4,used,age,mem[r,key].argmax(1)!=claim);used|=act
        old=pending.pop(0) if t>=LAG else None
        y=resolve(old['query']) if old else np.full(n,-1)
        p=advance(chan,t,key,claim,y,explore,age,act,lambda sel:sensor(act,sel));past=p['past'];before=mem[r,past].argmax(1)
        if old:
            assert (old['key']==past).all() and (old['query']==p['msg']).all()
            live=(p['apply'] if skip else y)>=0;idx=r[live]
            mem[idx,past[live]]=repair(old['proposal'][live],old['query'][live],y[live])[0]
            for h in pending:
                take=live&(h['key']==past);idx=r[take]
                if not len(idx):continue
                assert not skip
                proposal=model(w,h['x'][take],mem[idx,past[take]])[0]
                h['proposal'][take]=proposal;mem[idx,past[take]]=proposal;effort+=len(idx)
        mid=mem[r,past].argmax(1);prior=mem[r,key].argmax(1)
        z=model(w,p['x'],mem[r,key])[0];mem[r,key]=z;effort+=n
        query=choose(ask,prior,claim,z,draw);chan.ring[t%LAG,:,1]=query
        pending.append(dict(key=key,query=query,x=p['x'],proposal=z))
        out.append(np.column_stack([before,mid,prior,mem.argmax(2),act,p['sel'],p['bits'],query,y]).astype('i1'))
    return np.stack(out),effort


def evaluate(i,bank,dual,tick=lambda:None,check=False):
    d,e,init=worlds(500+i);draw=np.random.default_rng(114790+i).integers(4,size=(T,N));groups={};passed=True
    for g in GROUPS:
        groups[g]={}
        for c in CASES:
            scores={};acc={}
            for arm,(name,ask) in ARMS.items():
                stream=feed(d,e,g,c,draw)
                if name=='dual':tr,num=run(dual,ask,init,stream,tick);num*=2
                else:tr,num=single(bank[name],ask,init,stream,arm=='skip',tick)
                if check and arm=='mix':
                    again,amount=single(bank[name],ask,init,feed(d,e,g,c,draw,tr),False,tick)
                    np.testing.assert_array_equal(again,tr);assert amount==num
                score,acc[arm]=assess(d,e,init,c,g,tr,num);score['calls']=score.pop('pairs');scores[arm]=score
            for arm,q in scores.items():q['diff']=interval(acc['mix']-acc[arm])
            q=scores['mix'];ok=q['late']>.9 and q['hit']>.6*q['affected'] and q['wrong']<=.05*q['negative'] and q['miss']<=.1*q['need'] and min(scores[k]['diff'][0] for k in ('claim','linear','dual'))>0
            groups[g][c]=dict(arms=scores,passed=bool(ok));passed=passed and ok
    return dict(groups=groups,passed=bool(passed))
