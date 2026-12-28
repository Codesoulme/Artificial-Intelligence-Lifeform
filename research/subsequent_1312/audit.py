"""Verify normalized addresses, shared prefixes, Gram-matrix dynamics and all decisions."""
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read,fit_model


def indirect(keys,order,values,params):
    trans,out=params
    sim=np.einsum('bik,bjk->bij',keys,keys)
    n=order.shape[2]
    state=np.zeros((32,n,12))
    batch=np.arange(32)
    result=[]
    for r in range(12):
        for q in order[:,r,:].T:
            old=state[batch,q]
            sign=2*values[batch,r,q]-1
            new=np.tanh(old@trans[:12]+trans[13]+sign[:,None]*trans[12])
            state+=sim[batch,q,:,None]*(new-old)[:,None,:]
        z=state@out[:-1]+out[-1]
        result.append(1/(1+np.exp(-z)))
    return np.stack(result,axis=1)


def paths(t,mode,params,records,width):
    n=int(width)
    q=np.array(t['target'])
    x=np.array(t['keys'])
    order=np.array(t['order'])
    assert x.shape==(32,n,48) and np.all(np.sort(order,axis=2)==np.arange(n))
    assert np.allclose(np.linalg.norm(x,axis=2),1.,atol=1e-12,rtol=0)
    if mode=='near':
        for i,k in enumerate(q):
            v=x[i,(k+1)%n]
            u=x[i,k]
            normal=v-u*np.dot(u,v)
            v[:]=.8*u+.6*normal/np.linalg.norm(normal)
            assert abs(v@u-.8)<1e-11
    eye=np.tile(np.eye(n),(32,1,1))
    base=np.array(t['initial'])
    reply={}
    truth={}
    prefix={}
    for p in ['change','burst','steady']:
        values=np.repeat(base[:,None,:],12,axis=1)
        gold=values.copy()
        for i,k in enumerate(q):
            if p=='change':
                gold[i,5:,k]=1-base[i,k]
                values[i]=gold[i]
            elif p=='burst':
                values[i,5:7,k]=1-base[i,k]
        truth[p]=gold[:,5:]
        rec=records[f'{width}/{mode}/{p}']
        acts={}
        for m in ('assoc','isolated','separate'):
            raw=indirect(x if m=='assoc' else eye,order,values,params['separate' if m=='separate' else 'assoc'])
            assert np.allclose(raw,rec[m],atol=1e-9,rtol=0)
            if p=='change':
                prefix[m]=np.asarray(rec[m])[:,:7]
            if p=='burst':
                assert np.array_equal(prefix[m],np.asarray(rec[m])[:,:7])
            z=raw[:,5:]
            acts[m]=(z>=.8).astype(int)
            acts[m][(z>.2)&(z<.8)]=-1
        s=np.stack([values[:,i-2:i+1].sum(1) for i in range(5,12)],axis=1)
        acts['last']=values[:,5:]
        acts['vote']=s//2
        acts['agree']=np.select([s==0,s==3],[0,1],default=-1)
        reply[p]=acts
    return reply,truth


def tally(seq):
    wrong=sum(x>=0 and x!=y for y,x,change in seq)
    right=sum(x==y for y,x,change in seq)
    skip=len(seq)-right-wrong
    return dict(total=len(seq),correct=right,wrong=wrong,defer=skip,shift=sum(x[2] for x in seq),cost=4*wrong+skip)


def summarize(events,t):
    n=len(t['initial'][0])
    parts={k:[] for k in ['amb','change','burst','others','neighbor','both','stable']}
    by={k:[[] for _ in range(7)] for k in ('change','burst')}
    for i,q in enumerate(t['target']):
        for j in range(7):
            for k in range(n):
                parts['stable'].append(events[2][i][j][k])
                for a,p in enumerate(('change','burst')):
                    e=events[a][i][j][k]
                    parts['both'].append(e)
                    if k!=q:
                        parts['others'].append(e)
                        if k==(q+1)%n:
                            parts['neighbor'].append(e)
                    else:
                        parts['amb' if j<2 else p].append(e)
                        by[p][j].append(e)
                if j<2:
                    assert events[0][i][j][k][1]==events[1][i][j][k][1]
    result={k:tally(seq) for k,seq in parts.items()}
    assert result['amb']['total']==128 and result['amb']['correct']==result['amb']['wrong']
    result['prefix']=True
    result['byRound']={k:[tally(v) for v in seq] for k,seq in by.items()}
    return result


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    assert set(fit)=={'6','12'} and len(rows)==48
    groups={}
    checks={}
    for seed in ('282000','283000'):
        data=read(root/(seed+'.json.gz'))
        params,trace=fit_model(int(seed))
        assert data['trace']==trace and len(data['rows'])==12
        for w,t in fit.items():
            for mode in ('random','near'):
                name=f'{seed}/{w}/{mode}'
                choices,truth=paths(t,mode,params,data['rows'],w)
                group={}
                for m,v in choices['steady'].items():
                    seq=[np.stack([truth[p],choices[p][m],choices[p][m]!=v],axis=3).tolist() for p in ('change','burst','steady')]
                    assert seq==rows[name+'/'+m]
                    group[m]=summarize(seq,t)
                groups[name]=group
                z=group['assoc']
                checks[name+'/prefix']=True
                checks[name+'/amb']=z['amb']['defer']>=116
                for k in ('change','burst'):
                    assert z[k]['total']==160
                    checks[name+'/'+k]=z[k]['correct']>=144
                for k in ('others','neighbor','stable'):
                    r=z[k]
                    checks[name+'/'+k]=r['wrong']<=r['total']//100 and r['correct']*100>=95*r['total']
                checks[name+'/cost']=group['agree']['both']['cost']>=z['both']['cost']
    assert doc==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified associative updates, all causal prefixes and paired quizzes.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
