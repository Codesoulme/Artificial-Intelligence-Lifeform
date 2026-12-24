import numpy as np
from stream1109 import ci,N
from train import project
from route1116 import route
from retrieve1107 import vocabulary
NAMES='松竹兰梅柳枫杏梨风雨霜雪河溪山海'
CHARS='□东南西北'+NAMES+''.join(sorted(set('我见到了刚看找到听说别人想问请查一下在哪的是')))+'白夜班'
TEMPLATES=('查一下{}在哪','{}我想问一下','{}在哪','我想问{}在哪','我见到了{}','听说见到{}','{}我见到了','别人说找到{}')
METHODS=('nearest','exact','ridge','template','oracle')

def render(names):
    a=np.zeros((8,len(names),10),int)
    for i,t in enumerate(TEMPLATES):
        for j,(shift,name) in enumerate(names):
            text=shift+t.format(name);a[i,j,:len(text)]=[CHARS.index(c) for c in text]
    return a

def generate(ix):
    names=[[],[]]
    for i,a in enumerate(NAMES[:8]):
        for j,b in enumerate(NAMES[8:]):
            for shift in ('白班','夜班'):names[int((i+j)%4==0)].append((shift,a+b))
    np.testing.assert_array_equal(render(names[0])[0],vocabulary().reshape(96,10))
    rng=np.random.default_rng(111700);perm=rng.permutation(16);outside=[names[1][j*2+h] for j in perm for h in (0,1)]
    train=render(outside[:16])[[0,1,4,5]];test=render(names[0]+outside[16:])
    assert not set(v for _,v in outside[:16])&set(v for _,v in names[0]+outside[16:])
    rank=rng.random((N,96));rank[np.arange(N)[:,None],ix]=2;hold=rank.argsort(1)[:,:24]
    return dict(teach=train,queries=test,inside=ix,hold=hold,outside=np.tile(np.arange(96,112),(N,1)))

def phrases(words,mask):
    return [tuple(row[(row!=0)&~mask[row]].tolist()) for row in words.reshape(-1,10)]

def vectors(seq):
    n=len(CHARS);x=np.zeros((len(seq),n+n*n+1));x[:,-1]=1.
    for i,s in enumerate(seq):
        for a in s:x[i,a]+=1.
        for a,b in zip(s,s[1:]):x[i,n+a*n+b]+=1.
    return x

def fit(words,mask):
    s=phrases(words,mask);x=vectors(s);y=np.repeat([1.,1.,-1.,-1.],16)
    assert len(set(s))==4
    w=x.T@np.linalg.solve(x@x.T+np.eye(len(x)),y)
    return dict(weight=w,train=x,truth=y)

def infer(model,p,mask,form,net,writer,bank,words,tick):
    seq=phrases(words,mask);x=vectors(seq);logit=(x@model['weight']).reshape(words.shape[:2])
    known=np.any(np.all(x[:,None,:]==model['train'][[0,16]][None,:,:],axis=2),axis=1).reshape(logit.shape)
    q=writer.rewrite(words,mask,form,'ordered');unique,inv=np.unique(q.reshape(-1,10),axis=0,return_inverse=True)
    assert len(unique)==112
    match=(unique[:,None,:]==bank['q'][None,:,:]).all(2);exact=np.where(match.any(1),match.argmax(1),-1)
    features=[]
    for part in np.split(unique,8):
        tick();u,_,f,_=project(p,part[None,:,:],net);features.append((u*f)[0,:,64:])
    key=route(bank,np.concatenate(features));index=inv.reshape(logit.shape)
    return dict(exact=exact[index],nearest=key[index],logit=logit,template=known,canonical=q)

def report(z,d,table,w):
    assert np.array_equal(z['exact'][:,:96],np.tile(np.arange(96),(8,1))) and (z['exact'][:,96:]==-1).all()
    assert np.all(z['canonical']==z['canonical'][0]) and np.array_equal(z['nearest'][:,:96],z['exact'][:,:96])
    truth=np.broadcast_to(np.arange(8)[:,None]<4,z['exact'].shape)
    methods=dict(nearest=z['nearest'],exact=z['exact'],ridge=np.where(z['logit']>0,z['exact'],-1),template=np.where(z['template'],z['exact'],-1),oracle=np.where(truth,z['exact'],-1))
    rows=np.arange(N)[None,:,None];result={};passall=True
    for name,key in methods.items():
        summary={};counts={};active={};good=True
        for group in ('inside','hold','outside'):
            ix=d[group];k=key[:,ix];val=np.where(k>=0,table[rows,k],-1);call=val>=0
            nz=(k>=0)&np.any(w[rows,k]!=0,axis=-1)
            assert np.all(nz<=call)
            counts[group]=call.sum((1,2)).tolist();active[group]=nz.sum((1,2)).tolist()
            if group=='inside':
                valid=table[rows,ix[None,:,:]];assert (valid>=0).all();correct=val==valid
                counts['right']=correct[:4].sum((1,2)).tolist()
            for band,a in [('seen',0),('unseen',2)]:
                if group=='inside':
                    right=ci(correct[a:a+2].mean((0,2)));false=ci(call[a+4:a+6].mean((0,2)))
                    summary[band+'right']=right;summary[band+'statement']=false;good=good and right[0]>=.9 and false[2]<.05
                else:
                    false=ci(call[a:a+2].mean((0,2)));summary[band+group]=false;good=good and false[2]<.05
        result[name]=dict(passed=bool(good),summary=summary,counts=counts,active=active)
    assert np.all(np.ptp(z['logit'],axis=1)<1.e-9)
    return dict(passed=result['ridge']['passed'],logits=z['logit'][:,0].tolist(),results=result)
