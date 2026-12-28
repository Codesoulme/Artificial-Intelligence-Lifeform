"""Reconstruct feedback by group position and verify adaptive transcripts with bit masks."""
from pathlib import Path
from itertools import product
from collections import defaultdict
from math import log1p,exp
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from condition_1273.audit import load,source,conditions,answer,bags

WORLDS=('native','cross','exclude')


def questions():
    old=source('reader_1269','fit.json')['models']
    heads=source('split_1271','fit.json')
    params=[(old['joint'+n]['weights'],heads['hard'+n]['full']['coef']) for n in ['1','2']]
    weights=[[log1p(exp(x)) for x in w[16:18]] for w,_ in params]
    masks=conditions()
    slots=defaultdict(list)
    for layout in (35,34):
        doc=source('offset_1272',f'282000-c{layout}.json.gz')
        doc['rows']=doc['rows'][:2]
        for j,t,side,cue,obs,bank in bags(doc,6,weights):
            alt=side+1 if layout==35 or side%2==0 else side-1
            def correct(g,drop):
                values=[v for i,v in bank.items() if i//3==g and
                        not (drop and doc['questions'][6+i][:2]==doc['questions'][side][:2])]
                missing=set(range(4))-set(values)
                if len(values)==3 and len(missing)==1:
                    return missing.pop()
            target=dict(native=correct(side,False),cross=correct(alt,False),exclude=correct(alt,True))
            preds={'1':{},'2':{}}
            for rule,mask in masks.items():
                for u,(w,alpha) in enumerate(params):
                    hist=[0,0,0,0]
                    for code,values in obs.values():
                        if code in mask:
                            hist[values[u]]+=1
                    preds[str(u+1)][rule]=answer(hist,w,alpha)
            slots[cue].append((target,preds))
    return slots


def verify_path(matrix,targets,record,width,flip):
    used=set()
    count=len(matrix[0])
    current=(1<<count)-1
    log=[]
    options=[(i,a,sum((v==a)<<j for j,v in enumerate(row))) for i,row in enumerate(matrix[:216]) for a in range(4)]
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
    questions_by_cue=questions()
    previous=source('query_1274','fit.json')
    test=source('query_1274','decisions.json.gz')
    seen=set()
    checks={}
    groups={}
    harm={'1':False,'2':False}
    for n,cue,size,world in product(['1','2'],['34','35'],['small','wide'],WORLDS):
        name=f'{n}/{cue}/{size}/{world}'
        record=fit[name]
        meta=previous[n][cue][size]
        rules=meta['rules']
        matrix=[[pred[n][r] for r in rules] for _,pred in questions_by_cue[cue]]
        targets=[y[world] for y,_ in questions_by_cue[cue]]
        assert len(matrix)==432 and matrix[:216]==meta['matrix']
        head=meta['index']
        order=sorted(range(432),key=lambda i:(i!=head,i))
        assert set(record)=={'concrete','single','triple'}
        assert set(record['concrete'])=={'1','2','8','216','432'}
        for m in (1,2,8,216,432):
            replies=[i for i in order[:m] if targets[i] is not None]
            kept=[j for j in range(len(rules)) if all(matrix[i][j]==targets[i] for i in replies)]
            assert record['concrete'][str(m)]==dict(received=len(replies),kept=kept)
        groups[name]={}
        passed=True
        for method,events in record.items():
            if method!='concrete':
                assert set(events)=={'clean'}|{str(i) for i in range(events['clean']['n'])}
            groups[name][method]={}
            for trial,state in events.items():
                if method!='concrete':
                    verify_path(matrix,targets,state,1 if method=='single' else 3,
                                -1 if trial=='clean' else int(trial))
                ident=name+'/'+method+'/'+trial
                seen.add(ident)
                expected=[rules[j] for j in state['kept']]
                wrong=[]
                false=[]
                unresolved=[]
                total=0
                for k,r in test.items():
                    if r['cue']!=cue:
                        continue
                    total+=1
                    votes=[r[n]['votes'][x] for x in expected]
                    answerable=bool(votes) and all(v==votes[0] for v in votes)
                    result=votes[0] if answerable else None
                    if not answerable:
                        unresolved.append(k)
                    if result!=r['truth'][world]:
                        wrong.append(k)
                        if result is not None:
                            false.append(k)
                assert total==1008
                assert paths[ident]==dict(n=total,wrong=wrong,false=false,unresolved=unresolved,rules=expected)
                count=int(trial) if method=='concrete' else state['n']
                groups[name][method][trial]=dict(n=count,received=state.get('received',count),
                    kept=len(expected),wrong=len(wrong),false=len(false),unresolved=len(unresolved))
                if size=='small':
                    if method=='triple' or method=='single' and trial=='clean':
                        if wrong or unresolved or not expected or count>(6 if method=='triple' else 2):
                            passed=False
                    if method=='single' and trial!='clean' and false:
                        harm[n]=True
        if size=='small':
            checks[name]=passed
    for n in harm:
        checks[n+'-impact']=harm[n]
    assert seen==set(paths) and set(fit)==set(groups)
    assert summary==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Independently checked every physical answer, update, altered path and held-back error.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
