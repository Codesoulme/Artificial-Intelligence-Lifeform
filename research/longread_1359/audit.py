"""Sum every deterministic transition table under independent and joint measures."""
from pathlib import Path
from collections import Counter
import sys
import numpy as np
from train import ROOT,read
from factorlearn_1358.audit import evaluate_edges,FIXED,world,allowed,design
NAMES=['trained','fixed','one','local','marginal','redraw','joint','certain']


def check_stats(r,truth,v,joint,mode):
    hard=mode=='certain'
    actions=[]
    stats=Counter()
    for y,x,z in zip(truth,v,joint,strict=True):
        known=z==0 or z==1000000
        guess=(1 if x>500000 else 0) if abs(x-500000)>=(500000 if hard else 250000) else -1
        ref=-1 if 250000<z<750000 else int(z>500000)
        actions.append(guess)
        stats['different']+=int(guess!=ref)
        stats['actual']+=(1000000*y-x)**2
        stats['deviation']+=(x-z)**2
        stats['missed']+=int(known and guess<0)
        stats['knownError']+=int(known and guess>=0 and guess!=y)
        stats['uncertain']+=int(not known and guess>=0)
        stats['skip']+=int(guess<0)
        stats['correct']+=int(guess==y)
        stats['wrong']+=int(guess>=0 and guess!=y)
        stats['cost']+=0 if guess==y else 1 if guess==-1 else 4
    assert r==dict(stats,actions=actions)
    return stats


def audit(root):
    cfg=read(root/'fit.json')
    assert cfg==dict(test=6761590,lengths=list(range(12,28)),sizes=[3,5])
    docs=read(root/'score.json')
    rows=read(root/'decisions.json.gz')
    assert len(rows)==768
    groups={}
    checks={}
    seeds=('282000','283000')
    upstream=ROOT.parent/'factorlearn_1358/results'
    saved={s:read(upstream/(s+'.json.gz')) for s in seeds}
    raw={s:read(root/(s+'.json.gz')) for s in seeds}
    train=[i for i in range(64) if len(set((i%4,i//4%4,i//16)))<3]
    for size in (3,5):
        rng=np.random.default_rng(6761590+size)
        rules,bank,paths,masks,trace=world(size)
        bits=np.array(rules)
        factors={}
        for key,clusters in paths.items():
            q=bank[key[0]]
            factors[key]=[]
            for mask in clusters:
                states=(q[0],)+trace(rules[mask.bit_length()-1],q)
                factors[key].append({2*j+x:y for j,x,y in zip(q[1],states[:-1],states[1:],strict=True)})
        probes=list(range(len(bank),len(bank)+2*size))
        for j,q in enumerate(probes):
            factors[q,1]=[{j:1}]
        for i,(p,init,menus,_) in enumerate(design(5761580,False,size,train)):
            seq=[(int(rng.integers(2)),rng.integers(size,size=n).tolist()) for n in range(12,28)]
            outcomes=np.asarray([[trace(rule,q)[-1] for rule in rules] for q in seq])
            truth=outcomes[:,p].tolist()
            for mode in ('fixed','random'):
                tag=f'{size}/{mode}/{i}'
                exemplar=saved[seeds[0]]['records'][str(size)][i][mode]
                ids=init+[panel[step['chosen']] for panel,step in zip(menus,exemplar['report'],strict=True)]
                assert ids==exemplar['ids']
                answers=[trace(rules[p],bank[q])[-1] for q in ids]
                assert answers==exemplar['ys']
                hist=list(zip(ids,answers))
                keep=[n for n,rule in enumerate(rules) if all(trace(rule,bank[j])[-1]==y for j,y in hist)]
                joint=outcomes[:,keep].mean(1)
                local=[sum(v)/len(v) for v in allowed(hist,bank,paths,masks)]
                for s in seeds:
                    k=s+'/'+tag
                    case=raw[s][tag]
                    assert case['ids']==ids and case['ys']==answers and case['possible']==len(keep)
                    upstream_case=saved[s]['records'][str(size)][i][mode]
                    assert upstream_case['ids']==ids and upstream_case['ys']==answers
                    assert [a['chosen'] for a in upstream_case['report']]==[z['chosen'] for z in exemplar['report']]
                    assert case['truth']==truth
                    params=saved[s]['learned']['params']
                    probs=np.array([evaluate_edges(factors,size,hist,probes,params),
                                   evaluate_edges(factors,size,hist,probes,FIXED),
                                   evaluate_edges(factors,size,hist,probes,FIXED,1),local,bits[keep].mean(0)])
                    assert np.allclose(probs,case['probs'],rtol=0,atol=1e-10)
                    weights=np.prod(np.where(bits[None],probs[:,None],1-probs[:,None]),axis=2)
                    assert np.allclose(weights.sum(1),1,rtol=0,atol=1e-12)
                    reference=dict(zip(NAMES[:5],weights@outcomes.T))
                    reference['joint']=joint
                    chains=np.stack((1-probs[0],probs[0]),1).reshape(size,2,2)
                    reference['redraw']=[]
                    for a,steps in seq:
                        state=np.eye(2)[a]
                        for j in steps:
                            state=state@chains[j]
                        reference['redraw'].append(float(state[1]))
                    values=case['forecasts']
                    assert set(reference)==set(values)
                    for m,v in reference.items():
                        assert len(values[m])==16 and all(isinstance(z,int) and 0<=z<=1000000 and
                            abs(z-a*1e6)<=.500001 for z,a in zip(values[m],v))
                    known=sum(v in (0,1) for v in joint)
                    assert rows[k]['known']==known and len(rows[k]['methods'])==8
                    group=groups.setdefault(f'{s}/{size}/{mode}',dict(known=0,methods={m:Counter() for m in NAMES}))
                    group['known']+=int(known)
                    for m in NAMES:
                        v=values.get(m,values['joint'])
                        group['methods'][m].update(check_stats(rows[k]['methods'][m],truth,v,values['joint'],m))
    for size in (3,5):
        for mode in ('fixed','random'):
            label=f'{size}/{mode}'
            totals=Counter()
            for s in seeds:
                key=s+'/'+label
                r=groups[key]['methods']
                for m in ['local','certain','redraw']:
                    checks[key+'/'+m]=r[m]['cost']>r['trained']['cost']
                checks[key+'/known']=r['trained']['knownError']==0
                for metric in ['cost','actual']:
                    totals[metric]+=r['fixed'][metric]-r['trained'][metric]
            for metric in ['cost','actual']:
                checks[label+'/'+metric]=totals[metric]>0
    assert docs==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified table-weighted readouts, revisits, decisions and costs.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
