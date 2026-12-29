"""Fit four shared inference parameters from held-out response loss only."""
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,SEEDS

MAIN = 'learn'
MODES = (MAIN,'init','fixed','shuffle','adam')
SIZES = (8,12)


def worlds(seed,n):
    r = np.random.default_rng(seed)
    def perm():
        return np.stack([r.permutation(n) for _ in range(16)])
    addresses = np.c_[perm(),perm()+n]
    x = r.integers(4,size=(16,24,n,2*n))
    x[:,:,:,n:] %= 2
    left = np.stack([perm() for _ in range(24)],1)
    shifts = r.integers(1,n,size=(16,24,1))
    right = np.take_along_axis(left,(np.arange(n)+shifts)%n,2)
    b = np.arange(16)[:,None,None]
    row = np.arange(24)[None,:,None]
    col = np.arange(n)[None,None,:]
    branch = x[b,row,col,addresses[:,None,n:]]
    y = x[b,row,col,addresses[b,np.where(branch,right,left)]]
    changed = y.copy()
    q = r.integers(n,size=16)
    changed[np.arange(16),0,q] = (changed[np.arange(16),0,q]+r.integers(1,4,size=16))%4
    return addresses,x,left,right,y,changed


def items(x,left,right,y):
    n = left.shape[-1]
    return (x[:,:,:,:n]==y[:,:,:,None]).astype(float),x[:,:,:,n:],left,right


def readout(p,task):
    hit,bit,l,r = task
    n = l.shape[2]
    k = np.arange(len(p))[:,None,None]
    a = (p[k,0,l]*hit).sum(-1)
    b = (p[k,0,r]*hit).sum(-1)
    g = (p[:,1,None]*bit).sum(-1)
    return a,b,g


def update(task,theta):
    hit,bit,l,r = task
    count,rounds,n = l.shape
    strength = np.exp(theta[:2])
    floor,mix = 1/(1+np.exp(-theta[2:]))
    scores = np.zeros((count,2,n,n))
    p = np.full_like(scores,1/n)
    il,ir = l.argsort(2),r.argsort(2)
    def pool(evidence,inverse):
        return np.take_along_axis(np.log(floor+evidence),inverse[:,:,:,None],axis=2).sum(1)
    for _ in range(6):
        a,b,g = [z[:,:,:,None] for z in readout(p,task)]
        fact = pool(hit*(1-g)+g*b,il)+pool(hit*g+(1-g)*a,ir)
        op = np.log(floor+(1-bit)*a+bit*b).sum(1)
        scores = mix*scores+(1-mix)*np.stack([fact,op],1)*strength[None,:,None,None]
        p = np.exp(scores-scores.max(-1,keepdims=True))
        for _ in range(6):
            p /= p.sum(-2,keepdims=True)
            p /= p.sum(-1,keepdims=True)
    return p


def loss(tasks,theta):
    values = []
    for support,query in tasks:
        a,b,g = readout(update(support,theta),query)
        values.append(-np.log(a*(1-g)+b*g+1.e-9).mean())
    return float(np.mean(values))


def train():
    tasks = []
    for i,n in enumerate((4,6)):
        _,x,l,r,y,changed = worlds(13950001+i,n)
        answers = y.copy()
        answers[1::2] = changed[1::2]
        tasks.append((items(x[:,:12],l[:,:12],r[:,:12],answers[:,:12]),
                      items(x[:,12:16],l[:,12:16],r[:,12:16],y[:,12:16])))
    theta = np.array([0.,0.,-2.,0.])
    trace = []
    m,v = np.zeros(4),np.zeros(4)
    for step in range(1,33):
        eps = 1.e-4
        grad = np.array([(loss(tasks,theta+d)-loss(tasks,theta-d))/(2*eps) for d in eps*np.eye(4)])
        trace.append(dict(theta=theta.tolist(),grad=grad.tolist(),loss=loss(tasks,theta)))
        m,v = .9*m+.1*grad,.999*v+.001*grad**2
        theta -= .08*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1.e-8)
    return dict(theta=theta.tolist(),trace=trace,loss=loss(tasks,theta))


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
    print('Locked instructions',len(result))
