"""Independent coordinate reconstruction and exhaustive partition checks."""
from collections import defaultdict,Counter
from itertools import product
from pathlib import Path
from math import exp,log1p
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from condition_1273.audit import conditions,answer,source,load

MASKS=conditions()
RULES=sorted(MASKS)
TASKS=('native','cross','exclude')


def rebuild():
    f=source('reader_1269','fit.json')['models']
    g=source('split_1271','fit.json')
    params=[(f['joint'+n]['weights'],g['hard'+n]['full']['coef']) for n in '12']
    weights=[[log1p(exp(x)) for x in w[16:18]] for w,_ in params]
    original=defaultdict(list)
    generated=defaultdict(list)
    for layout in (35,34):
        doc=source('offset_1272',f'282000-c{layout}.json.gz')
        xs=doc['questions']
        targets=xs[:6]
        teaching=xs[6:24]
        for ep,history in enumerate(doc['rows'][:2]):
            known={}
            for t,e in enumerate(history['steps'],1):
                known[e['item']]=e['receipt']
                classes={}
                for i in known:
                    if sum(e['read']['coverage'][6+i])/2>.99:
                        a,b=e['read']['score'][6+i]
                        classes[i]=[max(range(4),key=lambda z:u*a[z]+v*b[z]) for u,v in weights]
                available=[teaching[i] for i in known]
                extras=[list(x) for x in product(range(16,20),range(24,28),[34,35])
                        if list(x) not in available+targets and all(any(item[j]==x[j] for item in available) for j in range(3))]
                for q in targets+extras:
                    table=[[],[]]
                    coords=[(q[0]==a)*4+(q[1]==b)*2+(q[2]==c) for a,b,c in teaching]
                    for name in RULES:
                        bins=[[0]*4 for _ in range(2)]
                        for pos,vals in classes.items():
                            if coords[pos] in MASKS[name]:
                                for k,value in enumerate(vals):
                                    bins[k][value]+=1
                        for k,(w,head) in enumerate(params):
                            table[k].append(answer(bins[k],w,head))
                    # Map the requested axis to an environment, excluding future inputs.
                    def truth(cue,drop=False):
                        group=2*(q[1]-24) if cue==34 else 2*(q[0]-16)+1
                        vals=[v for i,v in known.items() if i//3==group and not(drop and teaching[i][:2]==q[:2])]
                        remaining=set(range(4))-set(vals)
                        if len(vals)==3 and len(remaining)==1:
                            return remaining.pop()
                    y=dict(native=truth(q[2]),cross=truth(69-q[2]),exclude=truth(69-q[2],True))
                    (original if q in targets else generated)[str(q[2])].append(
                        ([layout,ep,t]+q,table,y,q in teaching))
    return original,generated


def best(matrix,indices):
    optimum=None
    for i,row in enumerate(matrix):
        counts=Counter(row[j] for j in indices)
        for label,size in counts.items():
            if label is not None and size!=len(indices):
                key=(abs(2*size-len(indices)),i,label)
                if optimum is None or key<optimum:
                    optimum=key
    return list(optimum[1:]) if optimum else None


def verify(tree,matrix,ids):
    assert ids==tree['kept']
    query=best(matrix,ids) if len(ids)>1 else None
    if query is None:
        assert set(tree)=={'kept'}
        return
    assert query==tree['query']
    i,label=query
    for word,bit in [('yes',True),('no',False)]:
        verify(tree[word],matrix,[j for j in ids if (matrix[i][j]==label)==bit])


def audit(root):
    fit=load(root/'fit.json')
    decisions=load(root/'decisions.json.gz')
    summary=load(root/'score.json')
    tests=source('query_1274','decisions.json.gz')
    old,novel=rebuild()
    groups={}
    checks={}
    for n,cue in product('12',['34','35']):
        name=n+'/'+cue
        spec=fit[name]
        raw=old[cue]+novel[cue]
        assert len(old[cue])==432
        expected=[r[1][int(n)-1] for r in raw]
        assert [r[0] for r in raw]==spec['keys'] and expected==spec['matrix']
        assert spec['future']==sum(r[-1] for r in novel[cue])
        keys=[k for k in sorted(tests) if tests[k]['cue']==cue]
        assert len(keys)==1008
        old_groups=None
        for mode,events in [('original',old[cue]),('generated',novel[cue]),('mixed',raw)]:
            tag=name+'/'+mode
            result=decisions[tag]
            tree=spec[mode]['tree']
            matrix=[r[1][int(n)-1] for r in events]
            verify(tree,matrix,list(range(27)))
            paths=spec[mode]['paths']
            classes=defaultdict(list)
            for j,col in enumerate(zip(*matrix,strict=True)):
                classes[col].append(j)
            blocks=sorted(classes.values())
            if mode=='original':
                old_groups=blocks
                fixes=[dict(leaf=l,first=best(expected[432:],l)) for l in blocks if len(l)>1]
                assert spec['repairs']==fixes
            for r,obj in paths.items():
                node=tree
                steps=[]
                while node.get('query'):
                    i,a=node['query']
                    v=events[i][2][r] if r in TASKS else matrix[i][RULES.index(r)]
                    steps.append([i,a,v==a])
                    node=node['yes' if v==a else 'no']
                assert obj==dict(kept=node['kept'],trace=steps)
                if r in RULES:
                    assert node['kept']==next(l for l in blocks if RULES.index(r) in l)
            pairs=[]
            for block in blocks:
                for i in block:
                    for j in block:
                        if j<=i:
                            continue
                        first=next((k for k in keys if tests[k][n]['votes'][RULES[i]]!=tests[k][n]['votes'][RULES[j]]),None)
                        pairs.append(dict(pair=[i,j],first=first))
            assert sorted(pairs,key=lambda x:x['pair'])==result['pairs']
            detail=groups[tag]=dict(questions=len(events),future=sum(r[-1] for r in events),
                classes=len(classes),separated=351-len(pairs),split=sum(x['first'] is not None for x in pairs))
            involved={i for p in decisions[name+'/original']['pairs'] if p['first'] for i in p['pair']}
            detail['rescue']=sum(any(i in block and set(paths[RULES[i]]['kept'])<set(block) for block in old_groups)
                                 for i in involved)
            for section,labels in [('rules',RULES),('tasks',TASKS)]:
                traces=[paths[z]['trace'] for z in labels]
                counts=[sum(events[i][0] not in [r[0] for r in old[cue]] for i,_,_ in path) for path in traces]
                detail[section]=dict(asked=sum(map(len,traces)),created=sum(counts),withNew=sum(c>0 for c in counts),
                                     maxDepth=max(map(len,traces)))
            for label in TASKS:
                check=dict(wrong=[],false=[],unresolved=[])
                for k in keys:
                    choice=[tests[k][n]['votes'][RULES[j]] for j in paths[label]['kept']]
                    value=choice[0]
                    if any(x!=value for x in choice):
                        check['unresolved'].append(k)
                        value=None
                    if value!=tests[k]['truth'][label]:
                        check['wrong'].append(k)
                        if value is not None:
                            check['false'].append(k)
                assert check==result[label]
            for field in ('false','wrong','unresolved'):
                detail[field]=sum(len(result[task][field]) for task in TASKS)
        checks[name]=bool(involved and detail['rules']['created'] and not (detail['wrong']+detail['unresolved']+detail['split']))
    assert set(groups)==set(decisions) and set(fit)==set(checks)
    assert summary==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Checked every question, split, terminal group, counterexample and task outcome.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
