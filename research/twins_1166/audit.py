"""Check twin timing and rescore all trajectories using the saved ledger."""
import json
import gzip
import math
import sys
from pathlib import Path


def audit(dest):
    report=json.loads((dest/'report.json').read_bytes())
    seeds=report['seeds']
    assert seeds in ([116600],list(range(116601,116697)))
    expected={(s,d) for s in seeds for d in ('majority_first','minority_first')}
    methods={'recent','majority','history','mixed','discount','replay','online'}
    totals={}
    diag={}
    def add(k,row):
        assert report['scores'][k][index]==row
        totals[k]=[x+y for x,y in zip(totals.get(k,[0]*len(row)),row,strict=True)]
    with gzip.open(dest/'events.jsonl.gz','rt') as stream:
        for line in stream:
            r=json.loads(line)
            s,d=r['seed'],r['direction']
            expected.remove((s,d))
            index=seeds.index(s)
            votes,q=r['votes'],r['q']
            assert all(len(r[k])==24 for k in ('q','votes','stable','change'))
            first=24
            for t in range(24):
                for j,v in enumerate(votes[t]):
                    different=r['stable'][t][j]!=r['change'][t][j]
                    assert different==(t>=12 and len(set(v))==2)
                    if j==q[t] and different:first=min(first,t+3)
            for name,truth in [('keep',r['stable']),('flip',r['change'])]:
                pred=r[name]['pred']
                assert set(pred)==methods
                recent=[0]*5
                theta=0.
                for t in range(24):
                    note=[0]*4
                    if t>=3:
                        j=q[t-3]
                        actual=truth[t-3][j]
                        note[j]=2*actual-1
                        v=votes[t-3][j]
                        if len(set(v))==2:
                            label=int(actual==int(sum(v)>1))
                            recent=recent[1:]+[2*label-1]
                            theta+=2*(label-1/(1+math.exp(-theta)))
                    assert r[name]['notes'][t]==note
                    assert r[name]['memory'][t][:5]==recent and abs(r[name]['memory'][t][5]-theta)<1.e-10
                    for j,v in enumerate(votes[t]):
                        maj=int(sum(v)>1)
                        assert pred['majority'][t][j]==maj
                        assert pred['recent'][t][j]==maj^(len(set(v))==2 and sum(recent)<0)
                        assert pred['online'][t][j]==maj^(len(set(v))==2 and theta<0)
                for m in methods:
                    a=[0]*8
                    prev=prior=r['initial']
                    for t,(row,target) in enumerate(zip(pred[m],truth,strict=True)):
                        assert set(row)<={0,1} and len(row)==len(target)==4
                        for j,value in enumerate(row):
                            if value!=target[j]:
                                a[0]+=1
                                if t>=12:
                                    a[1]+=1
                                    a[2]+=int(t<15)
                                    a[3+int(value==prev[j])]+=1
                                a[5]+=int(prev[j]==prior[j]==target[j])
                                a[6]+=int(t==23)
                                a[7]+=int(t>=15)
                        prev,prior=row,target
                    add(d+'/'+name+'/'+m,a)
            for m in methods:
                key=d+'/'+m
                z=diag.setdefault(key,dict.fromkeys(['corrected','harmed','visible','invisible','both_right'],0))
                keep,flip=[r[p]['pred'][m] for p in ('keep','flip')]
                assert keep[:first]==flip[:first]
                stale=0
                for t in range(12,24):
                    for j,(a,b) in enumerate(zip(keep[t],flip[t])):
                        y0,y1=r['stable'][t][j],r['change'][t][j]
                        if t>=15:stale+=int(a!=y1)
                        if a!=b:z['corrected' if b==y1 else 'harmed']+=1
                        if y0!=y1:
                            z['visible' if t>=first else 'invisible']+=1
                            z['both_right']+=int(y0==a and y1==b)
                add(d+'/stale/'+m,[stale])
    assert not expected and totals==report['totals'] and diag==report['diagnostic']
    print('recounted',28*len(seeds),'trajectories')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]))
