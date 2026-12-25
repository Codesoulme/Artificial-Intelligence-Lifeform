"""Recount stored binary decisions and validate the timing of individual disclosures."""
import gzip
import json
import sys
from pathlib import Path


def audit(dest):
    report=json.loads((dest/'report.json').read_bytes())
    seeds=report['seeds']
    assert seeds==[116400] or seeds==list(range(116401,116449))
    core=json.loads((dest/'core.json').read_bytes())
    assert core['seed']==seeds[0] and len(core['trace'])==25
    expected={(s,c) for s in seeds for c in ['instant','delay','stable','fast','independent']}
    cols={}
    with gzip.open(dest/'events.jsonl.gz','rt') as f:
        for line in f:
            doc=json.loads(line)
            s,c=doc['seed'],doc['case']
            expected.remove((s,c))
            delay=0 if c=='instant' else 3
            truth=doc['truth']
            assert all(len(doc[k])==24 for k in ('truth','answers','queries','disclosures','reliability','logits'))
            counts=[[8-b,b] for b in doc['calibration_errors']]
            assert len(counts)==3
            for t in range(24):
                note=[0]*4
                if t>=delay:
                    j=t-delay
                    i=doc['queries'][j]
                    note[i]=2*truth[j][i]-1
                    for u,answer in enumerate(doc['answers'][j][i]):
                        counts[u]=[.8*v for v in counts[u]]
                        counts[u][int(answer!=truth[j][i])]+=1
                assert note==doc['disclosures'][t]
                assert all(abs((g+1)/(g+b+2)-r)<1e-10 for (g,b),r in zip(counts,doc['reliability'][t],strict=True))
            assert set(doc['decisions'])=={'current','overwrite','filter','learned','replay'}
            for method,trace in doc['decisions'].items():
                key=c+'/'+method
                stats=[0]*7
                prev=doc['initial']
                prior=prev
                for t,(row,y) in enumerate(zip(trace,truth,strict=True)):
                    assert len(row)==len(y)==4 and set(row)<={0,1}
                    for i,value in enumerate(row):
                        note=doc['disclosures'][t][i]
                        if note and (method=='overwrite' or delay==0):assert value==int(note>0)
                        if method=='learned' and not (note and delay==0):
                            z=doc['logits'][t][i]
                            assert value==(prev[i] if abs(z)<1e-10 else int(z>0))
                        if value!=y[i]:
                            stats[0]+=1
                            if t>=12:
                                stats[1]+=1
                                stats[2]+=int(t<15)
                                stats[3+int(value==prev[i])]+=1
                            stats[5]+=int(prev[i]==prior[i]==y[i])
                            stats[6]+=int(t==23)
                    prev,prior=row,y
                assert stats==report['scores'][key][seeds.index(s)]
                cols[key]=[a+b for a,b in zip(cols.get(key,[0]*7),stats)]
                if s==seeds[0] and c=='delay' and method=='learned':
                    for step,answer in zip(core['trace'],[doc['initial']]+trace,strict=True):
                        assert step['expected']==answer+[2,3,2,3]
                        assert step['mismatch']==sum(a!=b for a,b in zip(step['read'],step['expected'],strict=True))
    assert not expected and cols==report['totals']
    assert sum(v['mismatch'] for v in core['trace'])==report['core_mismatch']
    print('recount',len(seeds)*5,'world conditions',len(seeds)*25,'traces')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]))
