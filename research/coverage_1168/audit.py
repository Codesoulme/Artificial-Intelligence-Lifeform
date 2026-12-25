"""Audit without loading the simulator or policy implementation."""
import sys
import gzip
import json
from pathlib import Path


def audit(path):
    data=json.loads((path/'report.json').read_bytes())
    seeds=data['seeds']
    assert seeds in ([116800],list(range(116801,116929)))
    assert data['methods']==['random','alternate','original','original_cap','broad','broad_cap']
    assert data['branches']==['keep','split','unanimous','both']
    expected={b+'/'+m for b in data['branches'] for m in data['methods']}
    missing=set(seeds)
    totals={}
    with gzip.open(path/'events.jsonl.gz','rt') as f:
        for line in f:
            w,traces=json.loads(line)
            missing.remove(w['seed'])
            cut=w['cut']
            assert 9<=cut<=14 and set(traces)==expected
            ballots=[[int(len(set(v))==2) for v in t] for t in w['votes']]
            for key,rows in traces.items():
                br,m=key.split('/')
                table=data['tables']['broad' if m.startswith('broad') else 'original']['values']
                y=w['truth'][br]
                state=[2,2]
                choices=[]
                prev=old=w['initial']
                stats=[0]*7
                first=24
                assert len(rows)==24
                for t,(idx,lv,pred) in enumerate(rows):
                    if t>=3:
                        j=rows[t-3][0]
                        k=ballots[t-3][j]
                        right=sorted(w['votes'][t-3][j])[1]==y[t-3][j]
                        state[k]=min(max(0,state[k]+2*int(right)-1),3)
                    assert lv==state
                    rank=[]
                    for j,k in enumerate(ballots[t]):
                        changes=t>=cut and (br=='both' or br=='split' and k==1 or br=='unanimous' and k==0)
                        assert y[t][j]==w['truth']['keep'][t][j]^int(changes)
                        if changes and j==idx:first=min(first,t+3)
                        assert pred[j]==sorted(w['votes'][t][j])[1]^int(state[k]<2)
                        score=table[k][state[k]][choices[-2:].count(k)]
                        if m=='random':score=0
                        if m=='alternate':score=int(t%2==k)
                        if m.endswith('_cap') and choices[-2:]==[1-k,1-k]:score=10
                        rank.append((score,-((j-w['order'][t])%4),j))
                        if pred[j]!=y[t][j]:
                            stats[0]+=int(cut+3<=t<cut+10)
                            stats[1]+=1
                            stats[2]+=int(prev[j]==old[j]==y[t][j])
                            stats[3]+=int(cut<=t<cut+3)
                            stats[4]+=int(cut<=t<cut+3 and prev[j]==old[j]==y[t][j])
                    assert idx==max(rank)[2]
                    if m.endswith('_cap') and len(set(ballots[t]))==2:
                        assert choices[-2:]!=[ballots[t][idx]]*2
                    choices.append(ballots[t][idx])
                    prev,old=pred,y[t]
                assert rows[:first]==traces['keep/'+m][:first]
                stats[5]=min(7,first-cut-3)
                stats[6]=int(stats[5]==7)
                assert stats==data['scores'][key][seeds.index(w['seed'])]
                totals[key]=[u+v for u,v in zip(totals.get(key,[0]*7),stats,strict=True)]
    assert not missing and totals==data['totals']
    print('recounted',len(seeds)*24,'trajectories')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]))
