"""Replay identical current reports under counterfactual histories."""
from pathlib import Path
import sys
import time
from train import (ROOT,read,save,digest,SEEDS,fingerprint,np,MAIN,CASES,ARMS,
                   prepare,choose,reports,rounded,joint,update,decide)


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        raw=read(root/(seed+'.json.gz'))
        policy,z=prepare(int(seed))
        assert raw['policy']==policy and raw['model']==z
        for k,u in zip(fit['widths'],fit['seeds']):
            saved=raw['records'][str(k)]
            p,idx=choose(policy,k,u,fit['count'])
            assert saved['checksum']==fingerprint(saved['body']) and saved['body']['idx']==idx
            x,y,_=reports(u,fit['count'],k)
            yes,same,r,flag=joint(u+100000,fit['count'],k)
            yes,same,r,flag=yes[:,idx],same[:,idx],r[idx],flag[idx]
            vals=x[idx].copy()
            vals[flag,2]=vals[flag,1]
            initial=np.array(saved['body']['old'])
            rates=dict(naive=np.zeros(len(idx)),single=np.ones(len(idx)),
                       pool=np.full(len(idx),z['l']+(z['h']-z['l'])*z['frac']),
                       rate=r,flag=flag.astype(float))
            for name,(lo,hi) in CASES.items():
                a=update(z,k,yes[lo:hi],same[lo:hi])
                if lo==0 and hi>=12:
                    assert np.array_equal(a,update(z,k,yes[12:hi],same[12:hi],initial))
                rates[name]=z['l']+(z['h']-z['l'])*a[:,1]
            methods={}
            for m,v in rates.items():
                obs=vals.copy()
                if m=='single':
                    obs[:,2]=obs[:,1]
                methods[m]=dict(results=decide(obs,p[idx],k,v).tolist(),forecast=rounded(v).tolist())
            eligible=rounded(p[:,0])>=7500000
            assert len(idx)==eligible.sum()//4
            rows[f'{seed}/{k}']=dict(n=int(eligible.sum()),prior=int(((x[:,0]!=y)&eligible).sum()),
                  y=y[idx].tolist(),obs=vals.tolist(),flag=flag.astype(int).tolist(),methods=methods)
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for key,z in rows.items():
        old=np.array(z['obs'])[:,0]
        y=np.array(z['y'])
        good=old==y
        copy=np.array(z['flag'])
        g=groups[key]=dict(n=z['n'],asked=len(y),prior=z['prior'],found=int((~good).sum()),
                           copied=int(copy.sum()),tests={})
        tests=g['tests']
        for name,rec in z['methods'].items():
            a=np.array(rec['results'])[:,0]
            delta=np.array(rec['forecast'],dtype=np.int64)-10000000*copy
            right=a==y
            wrong=(a>=0)&~right
            repair=int((~good&right).sum())
            damage=int((good&wrong).sum())
            cost=4*(z['prior']-g['found']+int(wrong.sum()))+int((a<0).sum())
            tests[name]=dict(repair=repair,damage=damage,net=repair-damage,cost=cost,
                  lost=int((good&(a<0)).sum()),withdraw=int((~good&(a<0)).sum()),
                  squared=int(delta@delta))
        checks[key+'/cold']=z['methods']['cold']==z['methods']['pool']
        for case in ('fresh','long'):
            tag=key+'/'+case
            r=tests[case]
            checks[tag+'/net']=r['net']>max(tests['pool']['net'],tests['single']['net'])
            checks[tag+'/rate']=5*r['net']>=4*tests['rate']['net']
            checks[tag+'/harm']=2*r['damage']<=tests['naive']['damage']
            checks[tag+'/cost']=r['cost']<min(4*z['prior'],tests['naive']['cost'])
            checks[tag+'/mse']=r['squared']<tests['pool']['squared']
        checks[key+'/recovery']=5*tests['long']['net']>=4*tests['fresh']['net']
    return dict(groups=groups,checks=checks,keep=all(checks.values()))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    model=read((Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')/'fit.json')
    rows=evaluate(model,Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')
    doc=score(rows,model)
    duration=time.perf_counter_ns()-start
    if len(sys.argv)==1:
        root=ROOT/'results'
        assert rows==read(root/'decisions.json.gz') and doc==read(root/'score.json')
        assert all(digest(root/k)==v for k,v in read(root/'records.json').items())
    else:
        root=Path(sys.argv[1])
        save(root,'decisions.json.gz',rows)
        save(root,'score.json',doc)
        save(root,'score-time.json',dict(ns=duration))
    print('Checked response transfer',doc['keep'])
