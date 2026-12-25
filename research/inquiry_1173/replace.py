"""After scoring only. Replace one probe and freeze every later query in the logged schedule."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
from run1173 import prev, guard, ARMS
import numpy as np


def collect(dest):
    report = json.loads((dest/'report.json').read_bytes())
    seeds = report['seeds']
    assert seeds==list(range(223000,223128))
    fit = report['fit']
    factual = {b:[] for b in ARMS}
    with gzip.open(dest/'events.jsonl.gz','rt') as f:
        ws = [json.loads(next(f)) for _ in seeds]
        for line in f:
            arm,policy,s,q,ans,detail,diag = json.loads(line)
            if policy=='probe':
                assert seeds[len(factual[arm])]==s
                factual[arm].append((q,ans,detail['own'][0],diag))
    result,examples = {},{}
    for arm,rows in factual.items():
        guard()
        queries,answers,packed,diag = map(np.array,zip(*rows))
        actual = np.unpackbits(packed.astype('u1'),axis=1,bitorder='little').reshape(128,32,2)
        _,k,m,y,_,_,cut = prev.ledger(ws,'alternate',[arm]*128)
        truth = (m==y).astype(int)
        sel = np.take_along_axis(k,queries[...,None],axis=2)[...,0]
        hits = np.take_along_axis(truth,queries[...,None],axis=2)[...,0]
        if arm=='noise':
            hits[np.arange(128),cut] ^= 1
        assert np.array_equal(hits[:,:29],answers)
        logs = prev.records(sel,hits)
        # The opposite type must be available. Use first eligible address, no label search.
        i,j = np.where(np.ptp(k[:,:26],axis=2)>0)
        selected = sel[i,j]
        starts = np.array([w['order'] for w in ws])[i,j]
        order = (starts[:,None]+np.arange(4))%4
        ranks = np.take_along_axis(k[i,j],order,axis=1)!=selected[:,None]
        alt = order[np.arange(len(i)),ranks.argmax(1)]
        assert np.all(k[i,j,alt]==1-selected)
        new = truth[i,j,alt] ^ ((arm=='noise') & (j==cut[i]))
        replace = 2*(1-selected)+new
        scores = np.zeros((len(i),3),int)
        sampled = np.zeros((len(i),3),int)
        for d in range(4):
            t = j+3+d
            for scenario in range(3):
                mem = logs[i,t].copy()
                assert np.array_equal(mem[:,d],2*selected+hits[i,j])
                if scenario==1:
                    mem[:,d] = -1
                if scenario==2:
                    mem[:,d] = replace
                raw = prev.features(np.repeat(mem,2,axis=0),np.tile([0,1],len(i)))
                accept = (prev.predict(raw,fit,'own')>=.5).reshape(-1,2)
                if scenario==0:
                    assert np.array_equal(accept,actual[i,t])
                error = np.take_along_axis(accept,k[i,t],axis=1)!=truth[i,t]
                scores[:,scenario] += error.sum(1)
                sampled[:,scenario] += error[np.arange(len(i)),queries[i,t]]
        cross = queries[i,j]!=diag[i,j,1]
        local = queries[i,j]!=diag[i,j,0]
        cover = diag[i,j,3].astype(bool)
        assert np.all(~cover | ~cross)
        for name,mask in [('both_available',np.ones(len(i),bool)),('coverage',cover),('ranking',~cover),
                          ('cross_changed',cross),('local_changed',local)]:
            dif = scores[:,2]-scores[:,0]
            removal = scores[:,1]-scores[:,0]
            proxy = sampled[:,1]-sampled[:,0]
            def counts(x):
                return [int(x[mask].sum()),int(((x>0)&mask).sum()),int(((x==0)&mask).sum()),int(((x<0)&mask).sum())]
            result[arm+'/'+name] = dict(n=int(mask.sum()),totals=scores[mask].sum(0).tolist(),
                substitute=counts(dif),drop=counts(removal),proxy=counts(proxy),
                proxy_zero_changed=int((mask&(proxy==0)&(dif!=0)).sum()),
                reverse=int((mask&(proxy*dif<0)).sum()))
            for sign in (1,-1):
                cases = np.flatnonzero(mask & (dif*sign>0))
                if len(cases):
                    u = cases[0]
                    examples[f'{arm}/{name}/{sign}'] = [seeds[i[u]],int(j[u]),int(queries[i[u],j[u]]),int(alt[u]),scores[u].tolist(),sampled[u].tolist()]
    payload = dict(results=result,examples=examples,source=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest())
    prev.env.write(dest/'replace.json',payload)
    print('paired substitutions',sum(v['n'] for k,v in result.items() if k.endswith('both_available')))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    collect(Path(sys.argv[1]))
