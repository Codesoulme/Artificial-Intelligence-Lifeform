import numpy as np
from feedback1119 import dataset,init
from binding1118 import counts,matrix,STYLE
from feedback1119 import HELD

def influence(i,m,d,tick):
    x,y,pool=dataset(111900+i);w,inv=init(x[:8],y[:8]);steps=[];delta=[];err=0.
    names=list(STYLE[0][0]+STYLE[0][1]+STYLE[1][0]+STYLE[1][1])+pool.tolist()+list(HELD[0]+HELD[1])
    z=d['scores'];path=m['activelog']
    for t,j in enumerate(m['activeorder']):
        tick();k=int(16+j);a=x[k];v=inv@a;den=1+a@v;res=y[k]-a@w;effect=(x@v)*(res/den)
        before=z[path[t]];after=z[path[t+1]];err=max(err,float(np.abs(after-before-effect).max()))
        wrong=lambda u:(u>0)!=(y>0)
        harm=~wrong(before)&wrong(after);gain=wrong(before)&~wrong(after);gain[k]=False;harm[k]=False
        steps.append(dict(teach=names[k],res=float(res),den=float(den),loss=[names[h] for h in np.flatnonzero(harm)],gain=[names[h] for h in np.flatnonzero(gain)],moves=[[names[h],float(before[h]),float(after[h])] for h in np.flatnonzero(harm|gain)]))
        delta.append(effect);w=w+v*res/den;inv=inv-np.outer(v,v)/den
    assert err<1.e-10
    hit=((z>0)==(y>0)).astype(int);edges=[]
    for mask in range(256):
        if mask%32==0:tick()
        for j in range(8):
            if mask&(1<<j):continue
            change=hit[mask|(1<<j)]-hit[mask];change[16+j]=0
            for h in range(8):
                if mask&(1<<h):change[16+h]=0
            edges.append([int(change[16:24].sum()),int(change[24:].sum()),int((change[16:24]<0).sum()),int((change[24:]<0).sum())])
    assert len(edges)==1024
    return dict(effect=np.stack(delta),edges=np.array(edges)),dict(steps=steps,error=err)

TRAIN=('回答@的问题','告诉@结果','回复@的提问','给@答案','解答@的疑问','向@说明情况')
NEW=('回应@的请求','向@报出方位','给@一个明确答复','告知@具体位置','把地址发给@','为@指出方向')
NEG=('别','不要','不必','不用','请勿','无需')
UNSEEN=('切勿','不需要','先别','不可以','莫要','禁止')
ITEM=('给@的答复','对@的回应','给@的回复','给@的答案','向@说明情况的安排','回答@问题的计划')

def pairs():
    def direct(stems,neg):return [('请'+s,n+s) for s,n in zip(stems,neg)]
    scope=[('不要取消'+s,'请取消'+s) for s in ITEM]
    return [direct(TRAIN,NEG),direct(NEW,NEG),direct(NEW,UNSEEN),scope]

def learn(i):
    p=pairs()[0];rng=np.random.default_rng(112000+i);order=rng.permutation(len(p))
    text=[v for j in order for v in p[j]];vocab=sorted(set().union(*(counts(t,3).keys() for t in text)))
    x=matrix(text,{k:j for j,k in enumerate(vocab)},3);y=np.tile([1.,-1.],len(p))
    diff=x[::2]-x[1::2];a=np.concatenate([diff,-diff]);labels=np.repeat([1.,-1.],len(p))
    def ridge(u,v):return u.T@np.linalg.solve(u@u.T+np.eye(len(u)),v)
    w=ridge(a,labels);offset=x.mean(0)@w
    return dict(vocab=np.array(vocab),contrast=w,intercept=np.array(offset),plain=ridge(x,y))

def evaluate(model):
    vocab={k:j for j,k in enumerate(model['vocab'])};out={}
    for k,group in zip(('train','new','word','scope'),pairs()):
        text=[v for pair in group for v in pair];x=matrix(text,vocab,3)
        out[k+'x']=x;out[k+'contrast']=(x@model['contrast']-model['intercept']).reshape(-1,2)
        out[k+'plain']=(x@model['plain']).reshape(-1,2)
    return out

def summarize(d,measures,trace):
    report={};means={};passed=True
    for k in ('train','new','word','scope'):
        x=d[k+'x'];_,idx=np.unique(x,axis=0,return_inverse=True);idx=idx.reshape(-1)
        ceiling=np.maximum(np.bincount(idx[::2],minlength=len(x)),np.bincount(idx[1::2],minlength=len(x))).sum()
        row=dict(ceiling=int(ceiling))
        for arm in ('contrast','plain'):
            val=d[k+arm];yes=val[:,0]>0;no=val[:,1]<=0
            row[arm]=dict(pairs=int((yes&no).sum()),miss=int((~yes).sum()),false=int((~no).sum()),scores=val.tolist())
            if k!='train':
                means[arm]=means.get(arm,0)+int((yes&no).sum())
                if arm=='contrast':passed=passed and (yes&no).mean()>=.9 and (~no).mean()<.05
        report[k]=row
    e=measures['edges'];return dict(passed=bool(passed and means['contrast']>means['plain']),groups=report,totals=means,net_loss=(e[:,:2]<0).sum(0).tolist(),net_gain=(e[:,:2]>0).sum(0).tolist(),any_harm=(e[:,2:]>0).sum(0).tolist(),trace=trace)
