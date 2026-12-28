"""Recompute scalar recurrences, switch windows and error counts independently."""
from pathlib import Path
import sys
import math
import numpy as np
from train import ROOT,read,fit_model,fingerprint


def dataset():
    rng=np.random.default_rng(761337)
    for k in (6,8):
        for i in range(48):
            values=rng.permutation(1000)[:k]
            draws=rng.integers(k,size=288).reshape(16,6,3)
            first=rng.permutation(6).tolist()
            iid=rng.integers(2,size=96).reshape(16,6)
            for case,switches in [('steady',[]),('once',[8]),('twice',[6,11]),('iid',[])]:
                linked=[]
                same=[]
                agree=[]
                for t in range(16):
                    flags=[bool(iid[t,j]) if case=='iid' else
                           bool(((first[j]<3)+sum(s<=t for s in switches))%2) for j in range(6)]
                    x,y,z=values[draws[t]].T
                    linked.append(flags)
                    same.append([s or bool(a==b) for s,a,b in zip(flags,x,y)])
                    agree.append([s or bool(a==b) for s,a,b in zip(flags,x,z)])
                yield f'{k}/{case}/{i}',k,switches,linked,same,agree


def audit(root):
    assert read(root/'fit.json')==dict(seed=761337,count=48,widths=[6,8])
    rows=read(root/'decisions.json.gz')
    assert len(rows)==768
    groups={}
    phases={}
    checks={}
    for seed in ('282000','283000'):
        raw=read(root/(seed+'.json.gz'))
        (w,u,b,v,d),trace=fit_model(int(seed))
        assert trace==raw['trace'] and len(raw['records'])==384
        for key,k,switches,flags,observed,match in dataset():
            rec=raw['records'][key]
            slots=[[[t,j],int(observed[t][j])] for t in range(8) for j in range(6)]
            snap=rec['state']
            assert snap['body']==dict(d=2,version=48,slots=slots)
            assert fingerprint(snap['body'])==snap['checksum']
            answers={}
            for j in range(6):
                state=np.zeros(8)
                prior=.5
                for t in range(16):
                    p=1/(1+math.exp(-float(v@state+d[0])))
                    assert abs(p-rec['p'][t][j]*1e-7)<5.001e-8
                    prob=prior+(1-prior)/k
                    choices=dict(rnn=p>=.75,shuffled=p>=.75,reset=1/(1+math.exp(-float(d[0])))>=.75,
                        last=t>0 and observed[t-1][j],always=True,defer=False,bayes=prob>=.75,oracle=flags[t][j])
                    for m,a in choices.items():
                        dest=(j+1)%6 if m=='shuffled' else j
                        answers.setdefault(m,[[False]*6 for _ in range(16)])[t][dest]=a
                    post=prior/prob if observed[t][j] else 0.
                    prior=.9*post+.1*(1-post)
                    state=np.tanh(w.T@state+b+(u if observed[t][j] else -u))
                    if t==7:
                        assert np.max(abs(np.array(rec['hidden'][j])-state))<1e-12
            assert rows[seed+'/'+key]==dict(methods=answers,sync=flags,match=match)
            label=seed+'/'+key.rsplit('/',1)[0]
            group=groups.setdefault(label,{})
            for m,act in answers.items():
                correct={(t,j) for t in range(16) for j in range(6) if act[t][j] and match[t][j]}
                wrong={(t,j) for t in range(16) for j in range(6) if act[t][j] and not match[t][j]}
                synced={(t,j) for t in range(16) for j in range(6) if flags[t][j]}
                vals=dict(n=96,correct=len(correct),wrong=len(wrong),defer=96-len(correct)-len(wrong),
                    cost=96-len(correct)+3*len(wrong),sync=len(synced),sync_ok=len(correct&synced))
                z=group.setdefault(m,{})
                for name,count in vals.items():
                    z[name]=z.get(name,0)+count
                for start,stop in zip(switches,switches[1:]+[16]):
                    for age in range(4):
                        end=start+age+1 if age<3 else stop
                        for state in (0,1):
                            indices={(t,j) for t in range(start+age,end) for j in range(6) if flags[t][j]==state}
                            item=phases.setdefault(f'{label}/{state}/{age}',{}).setdefault(m,[0,0,0])
                            item[0]+=len(indices)
                            item[1]+=len(indices&correct)
                            item[2]+=len(indices&wrong)
        for width in ('6','8'):
            prefix=seed+'/'+width+'/'
            difference=0
            for case in ('steady','once','twice'):
                k=prefix+case
                g=groups[k]
                z=g['rnn']
                difference+=z['cost']-g['bayes']['cost']
                checks[k+'/cost']=z['cost']<min(g[m]['cost'] for m in ('reset','shuffled','defer'))
                checks[k+'/sync']=z['sync_ok']/z['sync']>=.7
                if case!='steady':
                    free=phases[k+'/0/3']['rnn']
                    lock=phases[k+'/1/3']['rnn']
                    checks[k+'/stop']=free[2]/free[0]<=.10
                    checks[k+'/recover']=lock[1]/lock[0]>=.85
            checks[prefix+'filter']=difference/(3*4608)<=.05
    assert read(root/'score.json')==dict(groups=groups,phases=phases,checks=checks,keep=all(checks.values()))
    print('Rebuilt states, actions, switch-direction windows and costs.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
