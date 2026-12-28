"""Use explicit equivalence pairs and bit masks to check the complete report."""
from pathlib import Path
from collections import defaultdict
from itertools import product
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from verdict_1275.audit import questions,conditions,source,load,WORLDS

def verify_path(matrix,targets,record,width,flip):
    used=set()
    count=len(matrix[0])
    current=(1<<count)-1
    log=[]
    options=[(i,a,sum((v==a)<<j for j,v in enumerate(row))) for i,row in enumerate(matrix) for a in range(4)]
    for _ in range(8):
        parts=defaultdict(dict)
        for i,a,vec in options:
            if i in used:
                continue
            positive=current&vec
            negative=current^positive
            if positive and negative:
                parts[min(positive,negative)].setdefault(i,(i,a,positive))
        def cost(bucket):
            i,a,p=bucket[0]
            return abs(p.bit_count()-(current^p).bit_count()),i,a
        groups=[list(group.values()) for group in parts.values() if len(group)>=width]
        if not groups:
            break
        batch=min(groups,key=cost)[:width]
        main=batch[0][-1]
        answers=[]
        yes=0
        for i,a,pos in batch:
            bit=(targets[i]==a)!=(flip==len(used))
            used.add(i)
            opposite=pos!=main
            yes+=int(bit!=opposite)
            answers.append([i,a,bit,opposite])
        current=main if 2*yes>width else current^main
        log.append(dict(queries=answers,kept=[j for j in range(count) if current&(1<<j)]))
    assert record==dict(steps=log,n=len(used),kept=[j for j in range(count) if current&(1<<j)])


def audit(root):
    fit=load(root/'fit.json')
    paths=load(root/'decisions.json.gz')
    summary=load(root/'score.json')
    all_pools=questions()
    test=source('query_1274','decisions.json.gz')
    rules=sorted(conditions())
    classes={}
    groups={}
    checks={}
    totals=defaultdict(int)
    for n,cue in product(['1','2'],['34','35']):
        samples=[k for k in sorted(test) if test[k]['cue']==cue]
        assert len(samples)==1008
        outputs=[[test[k][n]['votes'][r] for k in samples] for r in rules]
        for label,lo,hi in [('both',0,432),('aligned',216,432),('shift',0,216)]:
            name=f'{n}/{cue}/{label}'
            spec=fit[name]
            raw=all_pools[cue][lo:hi]
            matrix=[[pred[n][r] for r in rules] for _,pred in raw]
            unused=set(range(27))
            partition=[]
            count=refined=0
            while unused:
                x=min(unused)
                block=[j for j in sorted(unused) if all(row[x]==row[j] for row in matrix)]
                unused.difference_update(block)
                witness=None
                seen=[]
                for j in block:
                    if any(outputs[j]==outputs[a] for a in seen):
                        continue
                    seen.append(j)
                    if len(seen)==2:
                        idx=next(k for k,(a,b) in enumerate(zip(outputs[x],outputs[j],strict=True)) if a!=b)
                        witness=dict(key=samples[idx],rules=[rules[x],rules[j]],outputs=[outputs[x][idx],outputs[j][idx]])
                count+=int(len(seen)>1)
                refined+=len(seen)
                partition.append(dict(members=block,distinct=len(seen),witness=witness))
            assert spec['classes']==[p['members'] for p in partition] and paths[name]['classes']==partition
            classes[name]=dict(groups=len(partition),split=count,refined=refined)
            for world in WORLDS:
                observed=[values[world] for values,_ in raw]
                compatible=set(range(27))
                for i,row in enumerate(matrix):
                    for a in range(4):
                        compatible={j for j in compatible if (observed[i]==a)==(row[j]==a)}
                assert compatible and spec[world]['full']==dict(n=4*(hi-lo),kept=sorted(compatible))
                modes=['active','full']+(['robust','fixed'] if label=='both' else [])
                assert set(spec[world])==set(paths[name][world])==set(modes)
                for mode in modes:
                    run=spec[world][mode]
                    if mode in ('active','robust'):
                        verify_path(matrix,observed,run,1 if mode=='active' else 3,-1)
                    if mode=='fixed':
                        remaining=set(range(27))
                        log=[]
                        for i in range(8):
                            reply=observed[i]==0
                            remaining={j for j in remaining if (matrix[i][j]==0)==reply}
                            log.append(dict(queries=[[i,0,reply,False]],kept=sorted(remaining)))
                        assert run==dict(n=8,kept=sorted(remaining),steps=log)
                    kept=run['kept']
                    assert compatible<=set(kept)
                    wrong=[]
                    false=[]
                    unresolved=[]
                    for i,k in enumerate(samples):
                        value=outputs[kept[0]][i]
                        if any(outputs[j][i]!=value for j in kept):
                            unresolved.append(k)
                            value=None
                        if value!=test[k]['truth'][world]:
                            wrong.append(k)
                            if value is not None:
                                false.append(k)
                    result=dict(wrong=wrong,false=false,unresolved=unresolved)
                    assert paths[name][world][mode]==result
                    ident=f'{name}/{world}/{mode}'
                    v=groups[ident]=dict(n=run['n'],kept=len(kept),same=compatible==set(kept))
                    for field,keys in result.items():
                        v[field]=len(keys)
                        v[field+'New']=len([k for k in keys if int(k.split('-')[-1])>5])
                    if mode!='full':
                        q=[p[0]+lo for s in run['steps'] for p in s['queries']]
                        v['aligned']=len([k for k in q if k>215])
                        v['rounds']=len(run['steps'])
                        v['switch']=next((i for i,k in enumerate(q,1) if k//216!=q[0]//216),None)
                    totals[label,mode]+=len(wrong)
                    if label=='both' and mode!='fixed':
                        checks[ident]=not (wrong or unresolved or set(kept)-compatible or v.get('rounds',0)>8)
        checks[n+'/'+cue]=all(totals['both','active']<totals[tag] for tag in [('shift','active'),('both','fixed')])
        totals.clear()
    assert set(fit)==set(paths)==set(classes)
    assert summary==dict(groups=groups,classes=classes,checks=checks,keep=all(checks.values()))
    print('Rebuilt full-information classes, all query paths and disagreement witnesses.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
