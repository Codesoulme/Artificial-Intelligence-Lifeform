"""Independent ledger recount, plus a scalar check of the ballot probe."""
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path


def audit(dest):
    r=json.loads((dest/'report.json').read_bytes())
    seeds=r['seeds']
    assert seeds==[116500] or seeds==list(range(116501,116565))
    expected={(c,s) for c in ('shared','independent','release','join','half','heterogeneous') for s in seeds}
    methods=['original','mixed','history','replay','multirate']
    core=json.loads((dest/'core.json').read_bytes())
    assert core['seed']==seeds[0] and len(core['trace'])==25
    totals={}
    split={}
    with gzip.open(dest/'events.jsonl.gz','rt') as stream:
        for line in stream:
            z=json.loads(line)
            c,s=z['case'],z['seed']
            expected.remove((c,s))
            votes,y,q=z['votes'],z['truth'],z['q']
            assert len(votes)==len(y)==len(q)==len(z['notes'])==len(z['agreement'])==24
            counts=[[8-b,b] for b in z['bad']]
            stats=split.setdefault(c,dict.fromkeys(methods+['split','correct'],0))
            order=[]
            for t in range(24):
                note=[0]*4
                if t>=3:
                    j=t-3
                    note[q[j]]=2*y[j][q[j]]-1
                    for k,a in enumerate(votes[j][q[j]]):
                        counts[k]=[.8*x for x in counts[k]]
                        counts[k][int(a!=y[j][q[j]])]+=1
                assert z['notes'][t]==note
                rates=[(a+1)/(a+b+2) for a,b in counts]
                rank=sorted(range(3),key=lambda k:-rates[k])
                order.append((rank,rates))
                for k in range(3):
                    prior=[v for step in votes[max(0,t-4):t] for v in step]
                    agree=sum(v[(k+1)%3]==v[(k+2)%3] for v in prior)/len(prior) if prior else .5
                    assert abs(agree-z['agreement'][t][k])<1e-12
                for j,v in enumerate(votes[t]):
                    if sum(v) in (1,2):
                        stats['split']+=1
                        minority=int(sum(v)==1)
                        stats['correct']+=int(y[t][j]==minority)
                        for m in methods:stats[m]+=int(z['pred'][m][t][j]==minority)
            for m in methods:
                a=[0]*7
                prev=prior=z['initial']
                for t,(row,truth) in enumerate(zip(z['pred'][m],y,strict=True)):
                    assert len(row)==len(truth)==4 and set(row)<={0,1}
                    for j,v in enumerate(row):
                        if v!=truth[j]:
                            a[0]+=1
                            if t>=12:
                                a[1]+=1
                                a[2]+=int(t<15)
                                a[3+int(v==prev[j])]+=1
                            a[5]+=int(prev[j]==prior[j]==truth[j])
                            a[6]+=int(t==23)
                    prev,prior=row,truth
                key=c+'/'+m
                assert a==r['scores'][key][seeds.index(s)]
                totals[key]=[u+v for u,v in zip(totals.get(key,[0]*7),a)]
            if c in ('shared','independent'):
                for k in range(6):
                    x=[]
                    for t in range(12,8,-1):
                        rank,wt=order[t]
                        v=votes[t][0] if t!=12 else [k%2 if j==k//2 else 1-k%2 for j in range(3)]
                        signed=[2*v[j]-1 for j in rank]
                        x+=signed+[a*wt[j] for a,j in zip(signed,rank)]+[wt[j] for j in rank]
                    x+=[z['notes'][12][0],(2*z['initial'][0]-1)*.7**13]
                    for m in ('original','mixed','history'):
                        a,b,w,d=r['weights'][m]
                        feat=x.copy()
                        if m=='history':feat.extend(x[i]*(2*z['agreement'][12][j]-1) for i,j in enumerate(order[12][0]))
                        assert len(feat)==len(a)
                        score=d[0]+sum(w[j][0]*math.tanh(b[j]+sum(row[j]*v for row,v in zip(a,feat))) for j in range(len(b)))
                        assert abs(score)>1e-10 and r['probe'][c][m][k][seeds.index(s)]==int(int(score>0)==k%2)
            if s==seeds[0] and c=='release':
                for row,v in zip(core['trace'],[z['initial']]+z['pred']['history'],strict=True):
                    assert hashlib.sha256(json.dumps(row['state'],sort_keys=True,separators=(',',':')).encode()).hexdigest()==row['sha']
                    assert row['expected']==v+[2,3,2,3]
                    assert row['mismatch']==sum(x!=y for x,y in zip(row['read'],row['expected'],strict=True))
    assert not expected and totals==r['totals'] and split==r['split']
    assert sum(row['mismatch'] for row in core['trace'])==r['core_mismatch']
    print('recounted',len(seeds)*30,'trajectories',len(seeds)*36,'interventions')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]))
