"""Use complete rule sets and their coordinate closures to audit every summary."""
from pathlib import Path
from collections import Counter
import sys
from train import ROOT,read
from pathrank_1361.audit import panels,world,prune,allowed,combine
NAMES=['beam','local','single','separate','fixed','random']


def audit(root):
    assert read(root/'fit.json')==dict(sizes=[5,6],source='pathrank_1361')
    rows=read(root/'decisions.json.gz')
    assert len(rows)==388
    seeds=['282000','283000']
    prior={s:read(ROOT.parent/'pathrank_1361/results'/(s+'.json.gz')) for s in seeds}
    raw={s:read(root/(s+'.json.gz')) for s in seeds}
    assert all(len(c)==194 for c in raw.values())
    groups={}
    checks={}
    regress=Counter()
    for size in [5,6]:
        rules,bank,paths,masks,trace=world(size)
        allmask=(1<<len(rules))-1
        def block(v):
            out=allmask
            for x,pair in zip(v,masks,strict=True):
                assert x in (-1,0,1)
                if x>=0:
                    out&=pair[x]
            return out
        def closure(mask):
            if not mask:
                return 0
            out=allmask
            for a,b in masks:
                if not mask&a:
                    out&=b
                if not mask&b:
                    out&=a
            return out
        for i,p,ids,seq in panels(size,bank):
            hist=[(j,trace(rules[p],bank[j])[-1]) for j in ids]
            clauses=sorted(prune([paths[label] for label in hist]),key=len)
            bound=allmask
            for row in clauses:
                bound&=closure(combine(row))
            keep=allmask
            for label in hist:
                keep&=combine(paths[label])
            assert keep and keep&bound==keep and (keep>>p)&1
            ones=[sum(1<<j for j,r in enumerate(rules) if trace(r,q)[-1]) for q in seq]
            def decide(mask,q):
                if mask and not mask&q:
                    return 0
                if mask and not mask&~q:
                    return 1
                return None
            for s in seeds:
                tag=f'{size}/{i}'
                k=s+'/'+str(size)
                old=prior[s][tag]
                assert old['ids']==ids and old['ys']==[y for _,y in hist]
                group=groups.setdefault(k,{m:Counter() for m in NAMES})
                assert set(raw[s][tag])==set(NAMES)
                for m in NAMES:
                    mode=m if m in ['fixed','random'] else 'learned'
                    steps=old['results'][mode]['steps']
                    cost=0
                    if m=='local':
                        blocks=[bound]
                    elif m=='beam':
                        blocks=list(map(block,steps[-1]['remaining']))
                    else:
                        beam=[allmask]
                        summaries=[]
                        for row,step in zip(clauses,steps,strict=True):
                            expanded={a&v for a in beam for v in row if a&v}
                            beam=list(map(block,step['remaining']))
                            assert set(beam)<=expanded
                            cost+=len(summaries)*len(row)
                            valid=combine(row)
                            summaries=[closure(b&valid) for b in summaries if b&valid]
                            loss=combine(expanded-set(beam))
                            if loss:
                                summaries.append(closure(loss))
                            if summaries and m=='single':
                                summaries=[closure(combine(summaries))]
                        blocks=[a&bound for a in beam+summaries if a&bound]
                    rec=raw[s][tag][m]
                    assert blocks==list(map(block,rec['regions'])) and cost==rec['checks']
                    cover=combine(blocks)
                    if m!='beam':
                        assert keep&cover==keep
                    a=Counter(checks=cost,regions=len(blocks),covered=int(keep&cover==keep),
                              coverage=round((keep&cover).bit_count()*1000000/keep.bit_count()),
                              extra=(cover&~keep).bit_count())
                    for ans,q in zip(rec['actions'],ones,strict=True):
                        assert ans==decide(cover,q)
                        known=decide(keep,q) is not None
                        truth=(q>>p)&1
                        a['correct']+=int(ans==truth)
                        a['wrong']+=int(ans==1-truth)
                        a['skip']+=int(ans is None)
                        a['cost']+=1 if ans is None else 4*int(ans!=truth)
                        a['known']+=int(known)
                        a['solved']+=int(known and ans==truth)
                        a['missed']+=int(known and ans is None)
                        a['uncertain']+=int(not known and ans is not None)
                    assert rows[s+'/'+tag][m]==dict(a)
                    if i<96:
                        group[m].update(a)
                    elif m=='separate':
                        regress[s]+=a['correct']
    for s in seeds:
        checks[s+'/regression']=regress[s]==5
    for k,g in groups.items():
        a=g['separate']
        checks[k+'/cover']=a['covered']==96
        checks[k+'/safe']=not (a['wrong']+a['uncertain'])
        checks[k+'/known']=20*a['missed']<=a['known']
        for m in ['local','fixed','random','single']:
            checks[k+'/'+m]=a['solved']>=g[m]['solved']
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified all range closures and decisions.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
