"""Delayed likelihood weighting on a common, evolving personal state."""
import numpy as np
from agelearn1138 import setup,frames,advance,process,policy,model,stats,interval,Channel,EYE,repair,N,T,LAG,GROUPS
from recurrent1133 import softmax

CASES=('on_change','reverse','delay','switch','matched')
ARMS=('online','half','temporal','blind','linear','shuffle')


def worlds(i):
    d,e,init=setup(100+i,False)
    t=np.arange(T)[:,None];mid=(t>=32)&(t<64)
    prev=d['truth'][np.maximum(t-1,0),np.arange(N),d['keys']]
    balanced=(prev==e['current'])&(np.random.default_rng(113900+i).random(prev.shape)<.4)
    for c,rev in [('switch',e['reverse']),('matched',balanced)]:
        e[c]=np.where(mid,rev,e['on_change'])
    return d,e,np.tile(init,(N,1))


class Gate:
    def __init__(self,n):
        self.odds=np.zeros(n)
        self.pending=np.zeros((LAG,n,2))

    def update(self,t,y):
        p=self.pending[t%LAG]
        if t<LAG:assert (y==-1).all()
        a=np.where(y[:,None]==1,p,1-p)
        delta=np.log(np.maximum(a[:,0],1.e-12))-np.log(np.maximum(a[:,1],1.e-12))
        self.odds=np.clip(.94*self.odds+np.where(y<0,0.,delta),-6.,6.)
        return 1/(1+np.exp(-self.odds))

    def combine(self,t,bank,x,prior,claim,alpha):
        blind=x.copy();blind[:,:,8:]=0.
        a=softmax(model(bank['temporal'],x,prior)[0]);b=softmax(model(bank['blind'],blind,prior)[0])
        r=np.arange(len(prior));self.pending[t%LAG]=np.column_stack([a[r,claim],b[r,claim]])
        return np.log(alpha[:,None]*a+(1-alpha[:,None])*b)


def simulate(bank,arm,init,feed,tick=lambda:None):
    n=len(init);r=np.arange(n);mem=3*EYE[init];chan=Channel(n);gate=Gate(n);out=[];alphas=[]
    for t,(key,claim,y,explore,age,sensor) in enumerate(feed):
        if t%24==0:tick()
        if t%4==0:used=np.zeros(n,bool)
        act=policy('active',t%4,used,age,mem[r,key].argmax(1)!=claim);used|=act
        p=advance(chan,t,key,claim,y,explore,age,act,lambda sel:sensor(act,sel))
        past=p['past'];before=mem[r,past].argmax(1)
        mem[r,past]=repair(mem[r,past],p['msg'],p['apply'])[0]
        mid=mem[r,past].argmax(1);prior=mem[r,key].argmax(1);x=p['x']
        if arm in ('temporal','blind','linear'):
            if arm=='blind':x[:,:,8:]=0.
            z=model(bank[arm],x,mem[r,key])[0];alpha=np.full(n,float(arm!='blind'))
        else:
            signal=y.copy()
            if arm=='shuffle':signal[y>=0]=np.roll(y[y>=0],1)
            if arm=='half':signal.fill(-1)
            alpha=gate.update(t,signal)
            z=gate.combine(t,bank,x,mem[r,key],claim,alpha)
        mem[r,key]=z;alphas.append(alpha)
        out.append(np.column_stack([before,mid,prior,mem.argmax(2),act,p['sel'],p['bits']]).astype('i1'))
    return np.stack(out),np.stack(alphas)


def evaluate(i,bank,tick=lambda:None,check=False):
    d,e,init=worlds(i);t=np.arange(T)[:,None];r=np.arange(N);out={};passed=True
    for g in GROUPS:
        out[g]={}
        for c in CASES:
            a=e[c]&(e['past']!=e['current']);scores={};current={};late={}
            for arm in ARMS:
                tr,alpha=simulate(bank,arm,init,frames(d,e,g,c),tick)
                assert (tr[:,:,13].reshape(-1,4,N).sum(1)==1).all()
                if check and arm in ('temporal','blind','linear'):
                    ref=process(bank[arm],arm,'active',init,frames(d,e,g,c),tick)
                    np.testing.assert_array_equal(tr,ref)
                if check and arm=='online':
                    rr,aa=simulate(bank,arm,init,frames(d,e,g,c,tr),tick)
                    np.testing.assert_array_equal(rr,tr);np.testing.assert_array_equal(aa,alpha)
                    missing=((k,m,np.full_like(y,-1),x,h,s) for k,m,y,x,h,s in frames(d,e,g,c))
                    assert (simulate(bank,arm,init,missing,tick)[1]==.5).all()
                if arm=='half':assert (alpha==.5).all()
                q,late[arm]=stats(d,tr[:,:,:13]);pred=tr[t,r,3+d['keys']];right=pred==e['current']
                wrong=~d['valid']&(tr[:,:,2]!=pred)&(pred==d['claim']);assert wrong.sum()==q['wrong']
                current[arm]=right.mean(0);parts=[]
                for b in (0,32,64):
                    sl=slice(b,b+32);parts.append(dict(weight=float(alpha[sl].mean()),current=float(right[sl].mean()),wrong=int(wrong[sl].sum()),age=float(e[c][sl].mean())))
                failure=None
                if wrong.any():
                    j,k=map(int,np.argwhere(wrong)[0]);failure=dict(step=j,world=k,key=int(d['keys'][j,k]),claim=int(d['claim'][j,k]),actual=int(e['current'][j,k]),prior=int(tr[j,k,2]),bits=tr[j,k,17:].tolist(),age=bool(e[c][j,k]),refresh=bool(tr[j,k,13]),weight=float(alpha[j,k]))
                q.update(current=float(right.mean()),hit=int((a&right).sum()),affected=int(a.sum()),parts=parts,first_wrong=failure,refresh=int(tr[:,:,13].sum()))
                scores[arm]=q
            for arm,q in scores.items():
                q.update(diff=interval(current['online']-current[arm]),late_diff=interval(late['online']-late[arm]))
            q=scores['online'];ok=q['late']>.9 and q['hit']>.6*q['affected'] and q['wrong']<=.05*q['negative'] and q['miss']<=.1*q['need'] and min(scores[k]['diff'][0] for k in ('temporal','blind','half'))>0
            out[g][c]=dict(arms=scores,passed=bool(ok));passed=passed and ok
    return dict(groups=out,passed=bool(passed))
