import numpy as np
import time
from state1121 import examples,net
ARMS=('select','locked','both','all','replay','oracle')

def generate():
    d=examples();use=d['group']<3;x=d['x'][use];y=d['y'][use];g=d['group'][use]
    outer=x[:,:8].argmax(1);act=x[:,8:16].argmax(1);state=x[:,16]
    trial=[];answers=[];where=[];truth=[]
    for a in range(4):
        for b in range(4):
            m=(outer==a)&(act==b);assert m.sum()==2
            for kind in (0,1):
                target=np.where(outer==a,state,y) if kind==0 else np.where((act==b)&(outer<4),0.,y)
                trial.append(x[m]);answers.append(target[m]);truth.append(target);where.append(kind)
    return dict(x=x,y=y,group=g,third=np.stack(truth),where=np.array(where)),dict(x=x[g<=1],y=y[g<=1],group=g[g<=1],trial=np.stack(trial),answers=np.stack(answers))

def optimize(w,x,y,mask,tick):
    w=w.copy();m=np.zeros_like(w);v=m.copy()
    for j in range(1,321):
        if not j%80:tick()
        loss,grad=net(x,w,False,y);grad*=mask;m=.9*m+.1*grad;v=.999*v+.001*grad*grad
        w-=.03*(m/(1-.9**j))/(np.sqrt(v/(1-.999**j))+1e-8)
    return w,net(x,w,False,y)[0]

def active(x):return np.r_[x[:,:8].any(0),False,x[:,8:16].any(0),False].astype(bool)

def step2(w,d,tick):
    x,y,g=(d[k] for k in ('x','y','group'));mask=active(x[g==1])&~active(x[g==0]);assert mask.sum()==4
    new,_=optimize(w,x[g==1],y[g==1],mask,tick)
    full,_=optimize(w,x[g==1],y[g==1],np.ones(18),tick)
    replay,_=optimize(w,x,y,np.ones(18),tick)
    return np.stack([new,new,new,full,replay,new])

def choose(w,x,y,tick):
    mask=active(x);assert mask.sum()==2;indices=np.flatnonzero(mask)
    values=[optimize(w,x,y,np.arange(18)==j,tick) for j in indices]
    losses=np.array([p[1] for p in values]);ix=int(np.argmin(losses))
    return values[ix][0],ix,losses

def runfit(w,d,tick):
    after=step2(w,d,tick);trials=[];cost=[];choices=[];losses=[];rng=np.random.default_rng(112200)
    for x,y in zip(d['trial'],d['answers']):
        target=np.empty_like(after[:5]);times=np.zeros(5)
        for j in rng.permutation(5):
            tick();start=time.perf_counter_ns();k=ARMS[j];prior=after[j]
            if k=='select':u,sel,err=choose(prior,x,y,tick)
            elif k=='locked':u=prior.copy()
            elif k=='both':u,_=optimize(prior,x,y,active(x),tick)
            elif k=='all':u,_=optimize(prior,x,y,np.ones(18),tick)
            else:
                keep=~np.any((d['x'][:,None,:]==x[None,:,:]).all(2),axis=1);assert keep.sum()==94
                u,_=optimize(prior,np.vstack([d['x'][keep],x]),np.r_[d['y'][keep],y],np.ones(18),tick)
            times[j]=(time.perf_counter_ns()-start)/1.e6;target[j]=u
        trials.append(target);cost.append(times);choices.append(sel);losses.append(err)
    return dict(after=after,learned=np.stack(trials),choices=np.array(choices),losses=np.stack(losses),cost=np.stack(cost))

def oracle(w,d,truth,tick):
    out=[]
    for x,y,which in zip(d['trial'],d['answers'],truth):
        pos=np.flatnonzero(active(x))[which];out.append(optimize(w,x,y,np.arange(18)==pos,tick)[0])
    return np.stack(out)

def predict(x,m,upper):
    second=np.stack([net(x,w,False) for w in m['after']]);third=[]
    for weights,u in zip(m['learned'],upper):third.append(np.stack([net(x,w,False) for w in np.vstack([weights,u])]))
    return dict(second=second,third=np.stack(third))

def stats(d,m,z):
    g=d['group'];y=d['y'];target=d['third'];changed=target!=y;assert changed.shape==(32,128) and np.all(changed.sum(1)==8) and changed.sum()==256
    out={};where=d['where'];choice=m['choices'];ok=choice==where
    for j,k in enumerate(ARMS):
        before=(z['second'][j]>.5)==y;right=(z['third'][:,j]>.5)==target
        old=np.broadcast_to(before,right.shape).astype(float);stable=~changed
        row=dict(second=[float(before[g==h].mean()) for h in range(3)],changed=float(right[changed].mean()),stable=float(right[stable].mean()),loss=float((old-right)[stable].mean()),whole=int(right.all(1).sum()),by_type=[float(right[changed&(where[:,None]==h)].mean()) for h in range(2)])
        if j<5:row['ms']=float(np.median(m['cost'][:,j]))
        out[k]=row
    row=out['select'];good=min(*row['second'],row['changed'],row['stable'],ok.mean())>=.9 and row['loss']<.05
    return dict(passed=bool(good),results=out,identified=int(ok.sum()),min_loss_gap=float(np.abs(np.diff(m['losses'],axis=1)).min()),agree=bool(np.array_equal(z['third'][:,0],z['third'][:,-1])))
