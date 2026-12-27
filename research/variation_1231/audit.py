"""Reconstruct outcomes and explicitly average loss over the four possible labels."""
import gzip,json,math,sys
from pathlib import Path
from itertools import permutations
HERE=Path(__file__).resolve().parent


def pick(v):return max(range(4),key=v.__getitem__)


def audit(root,path):
    data=json.loads(path.read_bytes());assert set(data)=={'282000','283000'}
    for seed,d in data.items():
        rows={(r['first'],r['mode'],r['number']):r for r in d['cases']}
        assert len(rows)==144;checked=set();pairs={}
        for f in root.glob(seed+'-c*-p*/trace.json.gz'):
            if f.parent.name.endswith('-p0'):continue
            doc=json.loads(gzip.decompress(f.read_bytes()));cue=doc['cue']
            for b in doc['batches']:
                for i,item in enumerate(b['rows']):
                    mode=b['mode'];k=doc['part']+i;t=cue,mode,k
                    assert t not in checked;checked.add(t);r=rows[t]
                    y=[None]*6
                    for s in item['steps']:
                        j=s['item'];assert y[j] in (None,s['receipt']);y[j]=s['receipt']
                    assert r['labels']==y and r['state']==s['updated']
                    if mode=='unique':
                        a,c=tuple(y[:3]),tuple(y[3:]);assert a!=c and c!=tuple((x+1)%4 for x in a)
                        assert pairs.setdefault(k,(a,c))==(a,c)
                        assert r['truth']==[(set(range(4))-set(v)).pop() for v in (a,c)]
                    else:
                        assert y[2] is None and y[5] is None if mode=='replay' else (y[2]==y[0] and y[5]==y[3])
                        assert r['truth']==[None,None]
                    for z,j,p in [(s,j,p) for j,p in enumerate(r['pred'])]+[(item['steps'][0],35-cue,r['blank'])]:
                        evidence=sum(z['fraction'][j])/2>.125
                        active=evidence and sum(z['coverage'][j])>1.98
                        assert active==p['active'] and evidence==p['evidence']
                        a=z['before'][j];b1=z['after'][j];delta=[v-u for u,v in zip(a,b1)]
                        assert (pick(b1),pick(a),pick(delta))==(p['native'],p['empty'],p['delta'])
                        for arm in ('previous','candidate','swap'):
                            gate=sum(z['previousEnergy'][j])>.25 if arm=='previous' else active
                            v=z['value'][1-j if arm=='swap' and j<2 else j]
                            scores=delta if gate else ([-4*u/sum(v) for u in v] if evidence and sum(v)>0 else a)
                            assert pick(scores)==p[arm]
                            if arm=='candidate':
                                prob=[math.exp(u)/sum(map(math.exp,scores)) for u in scores]
                                assert max(abs(x-y) for x,y in zip(p['p'],prob))<1e-10
                    assert r['old']==sum(pick(s['rank'][j])!=pick(s['before'][j]) for j in range(8,24))
                    assert r['oldOpen']==sum(sum(s['energy'][j])>0 for j in range(8,24))
        assert len(checked)==144
        for side in (0,1):assert {p[side] for p in pairs.values()}==set(permutations(range(4),3))
        passed=True
        for name,g in d['groups'].items():
            cue,m=name.split('-');block=[rows[int(cue),m,i] for i in range(24)]
            positions=[j for j,v in enumerate(block[0]['labels']) if v is not None]
            for arm in ('candidate','previous','native','empty','delta','swap'):
                hits=[sum(r['labels'][j]==r['pred'][j+2][arm] for r in block) for j in positions]
                assert hits==g[arm]['recall']
                if m=='unique':
                    correct=[r for r in block if all(r['truth'][i]==r['pred'][i][arm] for i in (0,1))]
                    assert len(correct)==g[arm]['both'] and sum(len(set(r['truth']))>1 for r in correct)==g[arm]['different']
            u=[p for r in block for j,p in enumerate(r['pred']) if j-2 not in positions]
            assert len(u)==g['unseen'] and sum(p['active'] for p in u)==g['falseOpen']
            assert all(sum(r[k] for r in block)==g[k] for k in ('old','oldOpen'))
            assert g['blankChange']==sum(r['blank']['candidate']!=r['blank']['empty'] for r in block)
            assert g['blankActive']==sum(r['blank']['evidence'] for r in block)
            test=min(g['candidate']['recall'])>=22 and not any(g[k] for k in ('old','oldOpen','falseOpen','blankChange','blankActive'))
            if m=='unique':
                stable=sum(all(rows[34,m,i]['pred'][j]['candidate']==rows[35,m,i]['pred'][j]['candidate'] for j in range(2)) for i in range(24))
                assert g['stable']==stable and g['different']==sum(len(set(r['truth']))>1 for r in block)
                test=test and stable>=22 and g['candidate']['both']>=22 and g['candidate']['different']-g['swap']['different']>=g['different']/2
            else:
                loss=sum(sum((x-(i==y))**2 for i,x in enumerate(p['p'])) for p in u for y in range(4))/(len(u)*4)
                assert abs(loss-g['brier'])<1e-10
                test=test and loss<=.76
            assert test==all(g['checks'].values());passed=passed and test
        assert passed==d['passed']
    print('Verified 288 histories, paired target decisions and ambiguity scores')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    if len(sys.argv)==1:audit(HERE/'results',HERE/'results/score.json')
    else:audit(*map(Path,sys.argv[1:]))
