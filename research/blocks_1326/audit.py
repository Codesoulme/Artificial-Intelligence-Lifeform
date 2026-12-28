"""Verify streams and targets, forward-filter all hidden states and replay actions."""
from pathlib import Path
from itertools import product
import sys
import numpy as np
from train import read,ROOT
import json



def generate(raw,rate):
    y=(raw[0,0]<.5).astype(int)
    e=(raw[1:,0]<4/29).astype(int)
    saved=[]
    for i in range(raw.shape[1]):
        if i:
            y=(y+(raw[0,i]<rate))%2
            e=(raw[1:,i]<(.08+.42*e)).astype(int)
        saved.append(np.vstack([(e+y)%2,y]))
    return np.stack(saved,axis=1)


def moments(seed):
    rng=np.random.default_rng(seed)
    d=t=0
    freq=[]
    for r in (.01,.05,.12,.30):
        a,b,_,_=generate(rng.random((4,32,4096)),r)
        mask=a!=b
        d+=mask.mean()/4
        t+=(mask[1:]!=mask[:-1]).mean()/4
        freq.append(((a[1:]!=a[:-1]).mean()+(b[1:]!=b[:-1]).mean())/2)
    error=.5-np.sqrt(.25-d/2)
    flip=.5-np.sqrt(.25-t/2)
    return dict(enter=flip/(2*(1-error)),stay=1-flip/(2*error),
                rates=[(x-flip)/(1-2*flip) for x in freq])


def forward(events,params):
    # Given truth, the first observation fixes the error bit of source A.
    rate=np.asarray(params['rates'])[:,None,None]
    copy=np.asarray([0,.5,1])[None,:,None]
    enter,stay=params['enter'],params['stay']
    e=enter/(1+enter-stay)
    def edge(old,new):
        p=np.where(old,stay,enter)
        return np.where(new,p,1-p)
    prior=None
    previous=None
    for left,right in np.transpose(np.array(events),(1,2,0)):
        now={}
        for y,r in product((0,1),repeat=2):
            if prior is None:
                w=.5*np.where(left!=y,e,1-e)*(e if r else 1-e)
                w=np.broadcast_to(w,(4,3,len(left)))
            else:
                w=sum(v*(rate if t!=y else 1-rate)*edge(previous!=t,left!=y)*edge(s,r)
                      for (t,s),v in prior.items())
            now[y,r]=w*(copy*(right==left)+(1-copy)*(right==(y^r)))
        z=sum(now.values()).sum(axis=(0,1))
        prior={k:v/z for k,v in now.items()}
        previous=left
    return sum(prior.values()).sum(0).T,(prior[1,0]+prior[1,1]).sum(0).T


def predict(terms):
    out=[]
    for k,(den,num) in enumerate(terms):
        def likelihood(subset):
            f=np.ones(len(den))
            for j,(m,_) in enumerate(terms):
                if j!=k:
                    f*=m[:,subset].mean(axis=1)
            return f
        def mix(m):
            single=sum(likelihood([r])*m[:,r] for r in range(3))/3
            pairs=sum(likelihood(q)*m[:,q].mean(1) for q in ([0,1],[1,2],[0,2]))/3
            local=likelihood([0,1,2])*m.mean(1)
            return np.stack([single+2*pairs+local,single+local,local,single],axis=1)
        out.append(mix(num)/mix(den))
    return np.stack(out,axis=1)


def stages(book):
    target=[v[:] for v in book['a']]
    n=len(target)
    history=[target.copy()]
    for k in (0,n-1,min(n-1,31),min(n-1,32)):
        u,v=target[k]
        target[k]=[u,1-v]
        history.append(target.copy())
    target[n//2]=None
    history.append(target.copy())
    target.append([1,0])
    history.append(target.copy())
    target[0]=None
    history.append(target.copy())
    x,z=target[1]
    target[1]=[x,1-z]
    history.append(target.copy())
    return history


def audit(root):
    fit=read(root/'fit.json')
    assert fit==dict(seed=761326,lengths=[31,32,33,64,512,2048],cases=['own','echo'])
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    checks={}
    groups={}
    assert len(rows)==24
    for seed in ('282000','283000'):
        data=read(root/(seed+'.json.gz'))
        params=moments(int(seed))
        for k,v in params.items():
            assert np.allclose(v,data['params'][k],rtol=0,atol=1e-13)
        rng=np.random.default_rng(761326)
        for n in fit['lengths']:
            books=[]
            for mode in ('own','echo'):
                record={}
                for j,k in enumerate('abcdefgh'):
                    a,b,_,_=generate(rng.random((4,6 if j else n,1)),.08)
                    copy=(mode=='echo') if not j else j%2==1
                    record[k]=np.column_stack([a[:,0],a[:,0] if copy else b[:,0]]).tolist()
                books.append(record)
            other=[forward([b[k] for b in books],params) for k in 'bcdefgh']
            paths=[stages(b) for b in books]
            full=[]
            for states in zip(*paths):
                values=[[pair for pair in series if pair is not None] for series in states]
                full.append(predict([forward(values,params)]+other))
            truth=np.stack(full,axis=1)
            assert truth.shape==(2,9,8,4)
            for j,mode in enumerate(('own','echo')):
                name=f'{n}/{mode}'
                key=seed+'/'+name
                row=rows[key]
                item=data['records'][name]
                p=truth[j]
                assert np.max(abs(np.asarray(row['p'])-p))<1e-10
                assert row['actions']==np.select([p>=.75,p<=.25],[1,0],default=-1).tolist()
                assert item['steps']==row['p'][:-1]
                body=item['snapshot']['body']
                assert body['slots']==dict(books[j],a=paths[j][-2])
                assert body['version']==n+42+7
                size=12*8*8*8
                m=(n+31)//32
                expected=dict(replay=4*size,tree=(2*n-1+7*11)*size,blocks=(2*m-1+7+4)*size)
                assert item['matrix']==row['matrix']==expected
                assert row['scanned']==min(32,n+1)
                assert item['scanned']==[min(32,n),1+(n-1)%32,min(32,n),
                    min(32,n) if n==32 else (min(32,n-32) if n>32 else n),
                    min(32,n-32*((n//2)//32)),1,min(32,n+1)]
                groups[key]=dict(matrix=expected,scanned=min(32,n+1))
                checks[key+'/scan']=max(item['scanned'])<=32
                if n>=512:
                    checks[key+'/space']=expected['blocks']/expected['tree']<=1/16
    assert doc==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified all probabilities, compact states, matrix sizes and scan bounds.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
