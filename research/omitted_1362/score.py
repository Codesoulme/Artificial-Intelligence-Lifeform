"""Compare uncertainty sets to exact rule consistency after predictions are frozen."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,read,save,digest,archive,pool,SEEDS,ARMS,MAIN
from pathrank_1361.train import matrix


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for size in fit['sizes']:
        bits=(np.arange(4**size)[:,None]>>np.arange(2*size))&1
        bank=matrix(pool(size),size)
        for s in map(str,SEEDS):
            data=archive(fit['source'],s+'.json.gz')
            for tag,cases in read(root/(s+'.json.gz')).items():
                if not tag.startswith(str(size)+'/'):
                    continue
                r=data[tag]
                keep=(bank[r['ids']]==np.array(r['ys'])[:,None]).all(0)
                known=[z in (0,1000000) for z in r['joint']]
                res={}
                for m,d in cases.items():
                    mask=np.zeros(len(bits),bool)
                    for region in d['regions']:
                        v=np.array(region)
                        mask|=((bits==v)|(v==-1)).all(1)
                    a=d['actions']
                    correct=sum(x==y for x,y in zip(a,r['truth']))
                    wrong=len(a)-correct-a.count(None)
                    res[m]=dict(correct=correct,wrong=wrong,skip=a.count(None),cost=4*wrong+a.count(None),
                                covered=int(keep[mask].sum()==keep.sum()),extra=int((mask&~keep).sum()),
                                coverage=round(int(keep[mask].sum())*1e6/int(keep.sum())),
                                known=sum(known),missed=sum(c and x is None for c,x in zip(known,a)),
                                uncertain=sum(not c and x is not None for c,x in zip(known,a)),
                                solved=sum(c and x==y for c,x,y in zip(known,a,r['truth'])),
                                checks=d['checks'],regions=len(d['regions']))
                rows[s+'/'+tag]=res
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for s in map(str,SEEDS):
        checks[s+'/regression']=sum(rows[s+'/5/'+str(i)][MAIN]['correct'] for i in (96,97))==5
        for size in fit['sizes']:
            k=s+'/'+str(size)
            r=[rows[k+'/'+str(i)] for i in range(96)]
            g={m:{f:sum(z[m][f] for z in r) for f in r[0][m]} for m in ARMS}
            groups[k]=g
            a=g[MAIN]
            checks[k+'/cover']=a['covered']==96
            checks[k+'/safe']=a['wrong']==a['uncertain']==0
            checks[k+'/known']=100*(a['known']-a['missed'])>=95*a['known']
            for m in ('local','single','fixed','random'):
                checks[k+'/'+m]=a['solved']>=g[m]['solved']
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
    print('Checked range summaries',doc['keep'])
