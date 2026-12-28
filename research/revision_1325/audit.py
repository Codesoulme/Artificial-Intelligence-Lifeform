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


def histories():
    rng=np.random.default_rng(761325)
    for n in (8,64,512):
        block={}
        for case,mask in [('echo','11111111'),('own','00000000'),('pairs','01010101')]:
            for j in range(8):
                original={}
                for k,c in zip('abcdefgh',mask):
                    a,b,_,_=generate(rng.random((4,n+1 if k=='a' else 6,1)),.08)
                    original[k]=np.column_stack([a[:,0],a[:,0] if c=='1' else b[:,0]]).tolist()
                block[f'{n}/{case}/{j}']=original
        yield n,block


def stages(history):
    correct=history[:-1]
    bad=[x[:] for x in correct]
    bad[0][1]^=1
    mid=len(correct)//2
    one=correct[:mid]+correct[mid+1:]
    two=one[:-1]
    more=two+[history[-1]]
    return [bad,bad+[correct[0]],correct,one,two,more,more[1:]]


def audit(root):
    from score import score
    doc=read(root/'score.json')
    fit=read(root/'fit.json')
    assert fit==dict(seed=761325,lengths=[8,64,512],count=8,cases=dict(echo=[1]*8,own=[0]*8,pairs=[0,1]*4))
    rows=read(root/'decisions.json.gz')
    assert len(rows)==144
    for seed in ('282000','283000'):
        data=read(root/(seed+'.json.gz'))
        params=moments(int(seed))
        assert len(data['records'])==72
        for k,v in params.items():
            assert np.allclose(v,data['params'][k],rtol=0,atol=1e-13)
        for n,block in histories():
            others=[forward([x[k] for x in block.values()],params) for k in 'bcdefgh']
            predicted=[]
            for stage in zip(*(stages(x['a']) for x in block.values())):
                predicted.append(predict([forward(stage,params)]+others))
            p=np.stack(predicted,axis=1)
            assert p.shape==(24,7,8,4)
            action=np.select([p>=.75,p<=.25],[1,0],default=-1)
            for i,(name,book) in enumerate(block.items()):
                row=rows[seed+'/'+name]
                source=data['records'][name]
                assert np.max(abs(np.array(row['p'])-p[i]))<1e-10
                assert action[i].tolist()==row['actions']
                assert row['p'][:5]==source['steps']
                assert row['matrix']==source['matrix']==(2*n-1)*12*8*8*8
                assert row['storage']==source['storage']==len(json.dumps(source['snapshot'],sort_keys=True).encode())
                assert row['work']==[n.bit_length()-1]*3+[n.bit_length()]
                active=book['a'][:-1]
                active[n//2]=active[-1]=None
                snap=source['snapshot']['body']
                assert snap['slots']==dict(book,a=active) and snap['version']==n+42+3
                assert snap['params']==data['params']
            group=doc['groups'][seed+'/'+str(n)]
            for label,x,y in [('append',1,2),('correction',0,2),('middle',2,3),('last',3,4),('first',5,6)]:
                for name,addr,m in [('target',slice(0,1),1),('other',slice(1,None),1),('isolated',slice(1,None),2)]:
                    delta=abs(p[:,x,addr,m]-p[:,y,addr,m])
                    assert int((action[:,x,addr,m]!=action[:,y,addr,m]).sum())==group[label][name]['action']
                    assert int((delta>1e-10).sum())==group[label][name]['prob']
                    assert abs(delta.max()-group[label][name]['maximum'])<1e-10
    assert score(rows,fit)==doc and doc['keep']
    print('Verified independent full replays, corrected states, withdrawal and continuation.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
