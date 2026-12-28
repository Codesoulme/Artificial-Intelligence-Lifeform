"""Group decisions and explicit source retention masks."""
from pathlib import Path
import sys
import time
from train import (ROOT,read,save,digest,SEEDS,fingerprint,np,MAIN,CASES,ARMS,
                   tasks,learn,advance,reliability,estimate,run_case,act)


def evaluate(fit,root=ROOT/'results'):
    history,y,cases=tasks(fit)
    rows={}
    for seed in map(str,SEEDS):
        raw=read(root/(seed+'.json.gz'))
        theta=learn(int(seed))
        _,state=advance(history,theta)
        assert theta==raw['theta'] and state==raw['state'] and fingerprint(state)==raw['checksum']
        p=reliability(theta,raw['state'])
        rec={}
        rates={}
        twins={}
        for case,(x,edge,sample) in cases.items():
            z=raw['records'][case]
            rates[case]=r=estimate(theta,sample)
            assert r==z['rate']
            for after in (False,True):
                stage=str(int(after))
                result={}
                for m in ARMS:
                    rate=CASES[case] if m=='rate' else r if m==MAIN else 0.
                    result[m]=run_case(x,p,m,after,rate,edge if m=='origin' else None).tolist()
                assert fingerprint(dict(items=result[MAIN]))==z['checks'][stage]
                if case=='independent':
                    assert result['origin']==result['naive']
                if case=='full':
                    present=np.tile([not after,False,True],(len(x),1))
                    assert result['origin']==act(x,p,present).tolist()
                if case=='partial':
                    same=x[:,0]==x[:,1]
                    alt=[run_case(x,p,'origin',after,0.,np.full(len(x),e)) for e in (False,True)]
                    twins[stage]=dict(n=int(same.sum()),different=int(((alt[0][:,0]!=alt[1][:,0])&same).sum()))
                rec[case+'/'+stage]=result
        rows[seed]=dict(theta=theta,rates=rates,records=rec,twins=twins)
    return rows


def score(rows,fit):
    _,y,cases=tasks(fit)
    pairs=cases['independent'][0]
    same=pairs[:,0]==pairs[:,1]
    assert np.array_equal(pairs[same],cases['full'][0][same])
    groups={}
    checks={}
    twins={}
    for seed,z in rows.items():
        twins[seed]=dict(same=int(same.sum()),partial=z['twins'],different=[])
        for stage in ('0','1'):
            a,b=[np.array(z['records'][c+'/'+stage]['origin'])[:,0] for c in ('independent','full')]
            twins[seed]['different'].append(int((same&(a!=b)).sum()))
        for case,rate in CASES.items():
            edge=cases[case][1]
            key=seed+'/'+case
            checks[key+'/estimate']=abs(z['rates'][case]-rate)<=.04
            for stage in ('0','1'):
                label=case+'/'+stage
                g=groups[seed+'/'+label]={}
                for m,vals in z['records'][label].items():
                    a,_,mask=np.array(vals).T
                    kept=(mask&2)!=0
                    lost=int((~edge&~kept).sum()+((mask&4)==0).sum())
                    skip=int((a<0).sum())
                    wrong=int(((a>=0)&(a!=y)).sum())
                    g[m]=dict(right=int((a==y).sum()),wrong=wrong,skip=skip,cost=4*wrong+skip,
                              retained=int((kept&edge).sum()),lost=lost,eligible=int(len(y)+(~edge).sum()))
                if stage=='0':
                    checks[key+'/cost']=100*g[MAIN]['cost']<=105*g['rate']['cost']
                    if rate:
                        checks[key+'/improve']=g[MAIN]['cost']<g['naive']['cost']
                else:
                    checks[key+'/clean']=g[MAIN]['retained']==0
                    checks[key+'/preserve']=20*g[MAIN]['lost']<=g[MAIN]['eligible']
                    checks[key+'/origin']=g['origin']['retained']==g['origin']['lost']==0
    return dict(groups=groups,checks=checks,twins=twins,keep=all(checks.values()))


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
