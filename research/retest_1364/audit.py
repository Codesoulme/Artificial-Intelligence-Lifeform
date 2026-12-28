"""Rebuild each location, event, rank and branch comparison from recorded arrays."""
from collections import Counter
from pathlib import Path
import sys
import math
from train import ROOT,read


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    prior=read(ROOT.parent/'relesson_1363/results/fit.json')
    slots=[[[18,26,34],[18,26,35],[19,26,34],[17,26,34],[16,26,34],[18,24,35],[18,27,35],[18,25,35]],
           [[19,24,34],[19,24,35],[16,24,34],[18,24,34],[17,24,34],[19,26,35],[19,25,35],[19,27,35]]]
    groups={}
    checks={}
    for turn,key in enumerate(('282000','283000')):
        data=read(root/(key+'.json.gz'))
        assert data['items']==slots[turn][::1-2*turn] and data['seed']==int(key)
        assert len(fit[key])==len(rows[key])==8
        g=Counter()
        blocks=[[] for i in range(5)]
        for j,pos in enumerate([0,1,2,3,4,5,0,5]):
            lesson=prior[key]['lessons'][j//6]
            source=lesson['values'][:]
            ids=lesson['ids'][:]
            for v in [source,ids]:
                v[5],v[pos]=v[pos],v[5]
            assert fit[key][j]==dict(pos=pos,values=source,ids=ids)
            v=source[pos]
            trials=[(6,3),(7,2),(6,0),(7,1)]
            sequence=dict(first=list(enumerate(source)),edits=[(pos,x) for x in [1-v,2,1-v,v]],
                          control=trials,live=trials)
            diag=[]
            def ranks(r):
                return [max(range(4),key=lambda k:a[k]+b[k]) for a,b in r['score']]
            for label,expected in sequence.items():
                prev=None if label=='first' else data['edits' if label=='live' else 'first'][-1]['after'][j]
                values=[] if label=='first' else source[:]
                for step,(k,x) in zip(data[label],expected,strict=True):
                    assert step['destinations'][j]==k and step['values'][j]==x
                    if prev is not None:
                        assert step['before'][j]==prev
                    prev=step['after'][j]
                    if k>=len(values):
                        values.append(x)
                    else:
                        values[k]=x
                    n=len(values)
                    r=step['reads'][j]
                    live=ranks(r)[:n]
                    assert len(live)==n
                    assert set(step['stats'][j])=={'m2.','m4.'}
                    stat=dict(low=sum(sum(c)<=.99*len(c) for c in r['coverage'][:n]),
                              invalid=sum(t['rank']!=n or max(t['current'],t['spill'])>1e-6 for t in step['stats'][j].values()),
                              reverse=live!=r['reverse'][:n] or r['coverGap']>1e-6 or r['scoreGap']>1e-6,
                              errors=sum(x!=y for x,y in zip(live,values)))
                    g.update(stat)
                    g['slots']+=n
                    diag.append(dict(stat,live=live,want=values[:]))
            assert diag==rows[key][j]['diagnostics']
            for i in range(5):
                a=data['control'][i-1] if i else data['first'][5]
                b=data['live'][i-1] if i else data['edits'][3]
                x,y=a['reads'][j],b['reads'][j]
                gaps=data['gaps'][i]
                assert all(0<=z[j] and math.isfinite(z[j]) for z in gaps.values())
                result=dict(target=0.,others=0.,new=0.,unseen=0.,knownFlip=0,unseenFlip=0,
                            state=max(z[j] for z in gaps.values()),equal=int(a['after'][j]==b['after'][j]))
                for k,(u,v) in enumerate(zip(ranks(x),ranks(y),strict=True)):
                    tag='target' if k==pos else 'others' if k<6 else 'new' if k<6+i else 'unseen'
                    diff=max(abs(x['score'][k][a0][b0]-y['score'][k][a0][b0]) for a0 in range(2) for b0 in range(4))
                    result[tag]=max(result[tag],diff)
                    result['unseenFlip' if tag=='unseen' else 'knownFlip']+=int(u!=v)
                assert result==rows[key][j]['panels'][i]
                blocks[i].append(result)
        checks[key+'/read']=g['errors']+g['low']+g['invalid']+g['reverse']==0
        result=dict(g,panels=[])
        for i,block in enumerate(blocks):
            result['panels'].append({k:(sum if k in ('knownFlip','unseenFlip','equal') else max)(z[k] for z in block) for k in block[0]})
            checks[key+'/'+str(i)]=all(r['knownFlip']==0 and all(r[k]<=1e-4 for k in ['target','others','new']) for r in block)
        groups[key]=result
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified paired histories and all drift calculations.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
