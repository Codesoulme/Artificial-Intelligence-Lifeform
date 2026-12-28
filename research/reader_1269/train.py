"""A 23-parameter readout trained only on T1267 question-answer examples."""
from pathlib import Path
from itertools import product
import gzip
import hashlib
import json
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parent
MODES=('joint1','joint2','noCue','oneGate','shuffle')
SEEDS=(282000,283000)


def read(p):
    data=p.read_bytes()
    return json.loads(gzip.decompress(data) if p.suffix=='.gz' else data)


def digest(p):
    data=p.read_bytes()
    return hashlib.sha256(data if p.suffix=='.gz' else data.replace(b'\r\n',b'\n')).hexdigest()


def archive(folder,name):
    root=ROOT.parent/folder/'results'
    assert digest(root/name)==read(root/'records.json')[name]
    return read(root/name)


def save(root,name,obj):
    root.mkdir(exist_ok=True)
    data=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    with (root/name).open('xb') as f:
        f.write(gzip.compress(data,mtime=0) if name.endswith('.gz') else data)


def examples(training):
    folder='response_1267' if training else 'cycle_1268'
    for seed,cue in product(SEEDS[:1] if training else SEEDS,(34,35)):
        doc=archive(folder,f'{seed}-c{cue}.json.gz')
        q=doc['questions']
        assert len(doc['rows'])==8 and len(q)==32
        for j,episode in enumerate(doc['rows']):
            seen=set()
            for step,e in enumerate(episode['steps'],1):
                seen.add(e['item'])
                obs=e['read']
                pool=[(q[i+4],obs['score'][i+4]) for i in sorted(seen) if sum(obs['coverage'][i+4])>1.98]
                for n,target in enumerate(q[:4]):
                    yield f'{seed}-{cue}-{j}-{step:02}-{n}',target,pool


def features(training):
    samples=list(examples(training))
    keys=[k for k,_,_ in samples]
    assert len(keys)==len(set(keys))==(1152 if training else 2560)
    code=np.zeros((len(keys),12),dtype=int)
    score=np.zeros((len(keys),12,2,4))
    mask=np.zeros_like(code,dtype=float)
    for i,(_,q,pool) in enumerate(samples):
        for j,(x,v) in enumerate(pool):
            code[i,j]=8*(q[2]-34)+sum(a for a,b,c in zip([4,2,1],x,q,strict=True) if b==c)
            score[i,j]=v
            mask[i,j]=1.
    return keys,(code,score,mask)


def labels(training,keys):
    doc=archive('response_1267' if training else 'cycle_1268','decisions.json.gz')
    def get(k):
        a,b=k.rsplit('-',1)
        v=doc[a]['gold'][int(b)]
        return 0 if v is None else v+1
    return np.array([get(k) for k in keys])


def softmax(a):
    t=np.exp(a-a.max(axis=-1,keepdims=True))
    return t/t.sum(axis=-1,keepdims=True)


def forward(w,batch,mode):
    index,score,mask=batch
    if mode=='noCue':
        index=index%8
    if mode=='oneGate':
        index=np.zeros_like(index)
    gates=1/(1+np.exp(-w[:16]))
    weight=gates[index]*mask
    coeff=np.logaddexp(w[16:18],0.)
    probs=softmax(coeff[0]*score[:,:,0]+coeff[1]*score[:,:,1])
    x=np.einsum('ij,ijk->ik',weight,probs)
    a,b,c,d,e=w[18:]
    z=a+b*x+c*x*x+(d*x+e*x*x).sum(axis=1,keepdims=True)
    return np.column_stack((np.zeros(len(z)),z)),(index,gates,weight,probs,x)


def objective(w,batch,y,mode):
    logits,(index,gates,weight,p,x)=forward(w,batch,mode)
    out=softmax(logits)
    correct=np.arange(len(y)),y
    loss=-np.log(out[correct]).mean()
    acc=int(np.count_nonzero(logits.argmax(1)==y))
    out[correct]-=1.
    dz=out[:,1:]/len(y)
    total=dz.sum(1,keepdims=True)
    grad=np.zeros_like(w)
    grad[18:]=[dz.sum(),(dz*x).sum(),(dz*x*x).sum(),(total*x).sum(),(total*x*x).sum()]
    a,b,c,d,e=w[18:]
    dx=dz*(b+2*c*x)+total*(d+2*e*x)
    dw=np.einsum('ik,ijk->ij',dx,p)
    grad[:16]=np.bincount(index.ravel(),weights=(dw*batch[2]).ravel(),minlength=16)*gates*(1-gates)
    du=weight[:,:,None]*p*(dx[:,None,:]-dw[:,:,None])
    grad[16:18]=np.einsum('ijk,ijlk->l',du,batch[1])/(1+np.exp(-w[16:18]))
    assert np.isfinite(loss) and np.isfinite(grad).all()
    return float(loss),acc,grad


def start(mode):
    w=np.random.default_rng(126902 if mode=='joint2' else 126901).normal(size=23)*.1
    w[16:18]+=2
    return w


def check(batch,y):
    w=start('joint1')
    def fg(x):
        return objective(x,batch,y,'joint1')
    grad=fg(w)[2]
    numeric=np.array([(fg(w+d)[0]-fg(w-d)[0])/2e-5 for d in np.eye(23)*1e-5])
    gap=float(abs(grad-numeric).max())
    assert gap<=1e-6
    return dict(gap=gap,analytic=grad.tolist(),numeric=numeric.tolist())


def fit(batch,y,mode):
    w=start(mode)
    m=np.zeros_like(w)
    v=np.zeros_like(w)
    curve={}
    if mode=='shuffle':
        y=np.random.default_rng(126903).permutation(y)
    for i in range(321):
        loss,right,g=objective(w,batch,y,mode)
        if i in (0,1,10,40,80,160,320):
            curve[str(i)]=dict(loss=loss,right=right)
        if i==320:
            break
        m=.9*m+.1*g
        v=.999*v+.001*g*g
        w-=.05*(m/(1-.9**(i+1)))/(np.sqrt(v/(1-.999**(i+1)))+1e-8)
    assert np.isfinite(w).all()
    return dict(weights=w.tolist(),curve=curve)


def train():
    keys,batch=features(True)
    y=labels(True,keys)
    grad=check(batch,y)
    counts=np.bincount(batch[0].ravel(),weights=batch[2].ravel(),minlength=16).astype(int)
    return dict(gradient=grad,counts=counts.tolist(),models={m:fit(batch,y,m) for m in MODES})


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    before=time.perf_counter_ns()
    result=train()
    duration=time.perf_counter_ns()-before
    if len(sys.argv)==1:
        assert result==read(ROOT/'results/fit.json')
    else:
        save(Path(sys.argv[1]),'fit.json',result)
        save(Path(sys.argv[1]),'fit-time.json',dict(ns=duration))
    print('Fitted on 1152 old demonstrations',result['gradient']['gap'],
          {k:v['curve']['320']['right'] for k,v in result['models'].items()})
