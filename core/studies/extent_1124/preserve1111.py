import numpy as np
from condition1110 import gelu
from margin import solve

ARMS=('base','trained','distill','ridge')

def features(data,w):
    return gelu(data[:,:64]@w.astype(float))[0]*data[:,64:96]

def calibrate(old,w0,w,b0):
    f=features(old,w)
    target=features(old,w0)@b0
    gram=f.T@f
    ridge=np.trace(gram)/32000
    distill=np.linalg.pinv(f)@target
    regular=np.linalg.solve(gram+ridge*np.eye(32),f.T@target)
    return np.stack([b0,b0,distill,regular]).astype('f')

def replace(p,w,b):
    params=p.copy()
    for j in range(2):
        s=slice(j*16,(j+1)*16)
        params[f'm4.P{j}a']=w[:,s].copy()
        params[f'm4.P{j}b']=b[s].copy()
    return params

def project(p,data,w0,b0,w,b):
    f=features(data,w)
    change=f@b-features(data,w0)@b0
    h=data[:,96:]+change@p['m4.out']
    scale=np.sqrt(np.mean(h*h,axis=-1,keepdims=True)+1e-5)
    read=p['final'].astype(float)[:,None]*p['tokens'][1:5].T
    return f/scale,h@read/scale,p['m4.out']@read

def personal(x,b,r,y,tick):
    d,_,low,norm,gap=solve(x,b,r,y,.05,tick)
    limited=(d*np.minimum(1.,3.59999/norm)[:,None,None]).astype('f')
    return dict(delta=limited,low=low,norm=norm,gap=gap,scores=b+x@limited@r)

def margin(z,y):
    correct=np.take_along_axis(z,y[...,None],axis=-1)[...,0]
    other=np.where(np.eye(4,dtype=bool)[y],-np.inf,z).max(-1)
    return float(np.min(correct-other))

def stats(m,z,ctrl,y,tick,verify):
    if verify:
        check=calibrate(m['old'],*m['w'],m['right'][0])
        np.testing.assert_array_equal(check,m['right'])
    def changes(a,b):return int((a.argmax(-1)!=b.argmax(-1)).sum())
    def ci(v,pair=False):
        rng=np.random.default_rng(111101)
        v=v.reshape(8 if pair else 16,-1).mean(1)
        return [float(v.mean()),*np.quantile(rng.choice(v,(4000,len(v))).mean(1),[.025,.975]).tolist()]
    scores={};flips=0
    for j,k in enumerate(ARMS):
        a={}
        for t in ('old','new'):
            v=z[k+t];ref=z['base'+t]
            a[t]=changes(v,ref)
            a[t+'rms']=float(np.sqrt(np.mean((v-ref)**2)))
            flips+=changes(v,m[k+t])
        a['public_norm']=float(np.linalg.norm(m['right'][j].astype(float)))
        if j>=2:
            if verify:
                result=personal(m[k+'x'],m[k+'new'],m['r'],y,tick)
                for name,v in result.items():np.testing.assert_array_equal(m[k+name],v)
            norm=np.linalg.norm(m[k+'delta'].astype(float),axis=(1,2));assert norm.max()<=3.6
            flips+=changes(z[k],m[k+'scores'])
            a.update(norm=np.quantile(m[k+'norm'],[0,.5,1]).tolist(),limited=int((m[k+'norm']>3.59999).sum()),actual_gap=margin(z[k],y),projected_gap=margin(m[k+'scores'],y),correct=int((z[k].argmax(-1)==y).sum()))
        scores[k]=a
    hit=(z['distill'].argmax(-1)==y).astype(float)
    refs={k:ctrl[k] for k in ('base','random','trained')}
    refs.update(swap=z['swap'],initial=z['distillnew'])
    gains={k:ci(hit-(v.argmax(-1)==y),k=='swap') for k,v in refs.items()}
    row=scores['distill']
    good=flips==0 and max(row['old'],row['new'])<=.05*y.size and row['old']<scores['trained']['old'] and hit.mean()>=.9 and min(gains[k][1] for k in ('base','random','swap'))>.10
    return dict(passed=bool(good),flips=flips,results=scores,gains=gains)
