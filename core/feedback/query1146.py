"""Ask a single retrospective binary question after predicting. No extra return."""
import numpy as np
from lag1145 import Gate,Channel,advance,policy,repair,EYE,stepper,frames,worlds,CASES,GROUPS,N,T,LAG,counts,interval
from temporal import model
from recurrent1133 import softmax

ARMS=('top','claim','prior','runner','random','half','fixed_sources')


def feed(d,e,g,c,draw,replay=None):
    # The learner receives key, claim, age, random choices and two restricted callbacks.
    r=np.arange(N)
    for t in range(T):
        def resolve(query):
            assert t>=LAG
            if replay is not None:
                np.testing.assert_array_equal(replay[t-LAG,:,20],query)
                return replay[t,:,21].astype(int)
            j=t-LAG;available=d['sparse'][j] if g=='sparse' else True
            return np.where(available,query==e['current'][j],-1)
        age=e[c][t]
        def sensor(act,sel):
            if replay is not None:
                np.testing.assert_array_equal(act,replay[t,:,13]);np.testing.assert_array_equal(sel,replay[t,:,14:17])
                return replay[t,:,17:20].astype(bool)
            sample=np.where(age&~act,e['past'][t],e['current'][t])
            from measure1132 import PART
            err=d['votes'][t,r[:,None],sel]!=d['valid'][t,:,None]
            return PART[4:7,sample].T^err
        yield d['keys'][t],d['claim'][t],d['explore'][t],age,draw[t],sensor,resolve


def propose(bank,x,prior,alpha):
    blind=x.copy();blind[:,:,8:]=0.
    a=softmax(model(bank['temporal'],x,prior)[0]);b=softmax(model(bank['blind'],blind,prior)[0])
    return np.log(alpha[:,None]*a+(1-alpha[:,None])*b),a,b


def choose(arm,prior,claim,z,draw):
    if arm=='prior':return prior
    if arm=='claim':return claim
    if arm=='random':return draw
    if arm=='runner':return np.argsort(-z,axis=1,kind='stable')[:,1]
    return z.argmax(1)


def local_replay(bank,mem,pending,old,y):
    r=np.arange(len(y));past=old['key'];live=y>=0;effort=0
    idx=r[live];mem[idx,past[live]]=repair(old['proposal'][live],old['query'][live],y[live])[0]
    for h in pending:
        take=live&(h['key']==past);idx=r[take]
        if not len(idx):continue
        proposal=propose(bank,h['x'][take],mem[idx,past[take]],h['alpha'][take])[0]
        h['proposal'][take]=proposal;mem[idx,past[take]]=proposal;effort+=len(idx)
    return effort


def run(bank,arm,init,stream,tick=lambda:None,chooser=choose):
    n=len(init);r=np.arange(n);mem=3*EYE[init];chan=Channel(n);gate=Gate(n);pending=[];out=[];effort=0
    for t,(key,claim,explore,age,draw,sensor,resolve) in enumerate(stream):
        if not t%24:tick()
        if not t%4:used=np.zeros(n,bool)
        act=policy('active',t%4,used,age,mem[r,key].argmax(1)!=claim);used|=act
        old=pending.pop(0) if t>=LAG else None
        y=resolve(old['query']) if old else np.full(n,-1)
        feedback=y if arm!='fixed_sources' else np.full_like(y,-1)
        p=advance(chan,t,key,claim,feedback,explore,age,act,lambda sel:sensor(act,sel))
        past=p['past'];before=mem[r,past].argmax(1)
        if old:
            assert (old['key']==past).all() and (old['query']==p['msg']).all()
            effort+=local_replay(bank,mem,pending,old,y)
        mid=mem[r,past].argmax(1);prior=mem[r,key].argmax(1)
        alpha=gate.update(t,y if arm!='half' else np.full_like(y,-1))
        z,a,b=propose(bank,p['x'],mem[r,key],alpha);mem[r,key]=z;effort+=n
        query=chooser(arm,prior,claim,z,draw);assert query.shape==(n,) and ((0<=query)&(query<4)).all()
        # For source calibration the verified query, not necessarily the claim, is the target.
        chan.ring[t%LAG,:,1]=query;gate.pending[t%LAG]=np.column_stack([a[r,query],b[r,query]])
        pending.append(dict(key=key,query=query,alpha=alpha,x=p['x'],proposal=z))
        out.append(np.column_stack([before,mid,prior,mem.argmax(2),act,p['sel'],p['bits'],query,y]).astype('i1'))
    return np.stack(out),effort


def assess(d,e,init,c,g,tr,effort):
    assert (tr[:,:,13].reshape(-1,4,N).sum(1)==1).all()
    y=tr[:,:,21];q=tr[:,:,20];available=d['sparse'][:-3] if g=='sparse' else np.ones_like(y[:-3],bool)
    assert (y[:3]==-1).all() and np.array_equal(y[3:],np.where(available,q[:-3]==e['current'][:-3],-1))
    score,acc=counts({**d,'full':g=='full'},e,init,c,tr)
    score.update(pairs=effort,visible=int((y>=0).sum()),positive=int((y==1).sum()),different=int((q!=d['claim']).sum()),refresh=int(tr[:,:,13].sum()))
    return score,acc


def evaluate(i,bank,tick=lambda:None,check=False):
    d,e,init=worlds(300+i);draw=np.random.default_rng(114600+i).integers(4,size=(T,N));groups={};passed=True
    for g in GROUPS:
        groups[g]={}
        for c in CASES:
            scores={};acc={}
            for arm in ARMS:
                tr,effort=run(bank,arm,init,feed(d,e,g,c,draw),tick)
                if check and arm=='claim':
                    ref=stepper(bank,'replay',init,frames(d,e,g,c),tick)[0]
                    np.testing.assert_array_equal(tr[:,:,:20],ref)
                if check and arm=='top':
                    repeated,num=run(bank,arm,init,feed(d,e,g,c,draw,tr),tick)
                    np.testing.assert_array_equal(tr,repeated);assert effort==num
                    alternative={**e,'current':e['current'].copy()};alternative['current'][46:]=(alternative['current'][46:]+1)%4
                    # Keep sensor data fixed and change only verdicts for requests from step 46.
                    def swapped():
                        for a,b in zip(feed(d,e,g,c,draw),feed(d,alternative,g,c,draw)):
                            yield (*a[:-1],b[-1])
                    other,_=run(bank,arm,init,swapped(),tick)
                    np.testing.assert_array_equal(tr[:49],other[:49])
                scores[arm],acc[arm]=assess(d,e,init,c,g,tr,effort)
            for arm,q in scores.items():q['diff']=interval(acc['top']-acc[arm])
            q=scores['top'];ok=q['late']>.9 and q['hit']>.6*q['affected'] and q['wrong']<=.05*q['negative'] and q['miss']<=.1*q['need'] and min(scores[k]['diff'][0] for k in ('claim','runner','half'))>0
            groups[g][c]=dict(arms=scores,passed=bool(ok));passed=passed and ok
    return dict(groups=groups,passed=bool(passed))
