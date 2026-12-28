"""Independent mask enumeration and positional reconstruction of synthetic histories."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import product
from math import log1p,exp
import gzip
import hashlib
import sys
import json

HERE=Path(__file__).resolve().parent
TASKS=['native','cross']
MODES=['main','closed','long','switched','silent']


def load(p):
    data=p.read_bytes()
    return json.loads(gzip.decompress(data) if p.suffix=='.gz' else data)


def source(folder,name):
    p=HERE.parent/folder/'results'
    raw=(p/name).read_bytes()
    assert hashlib.sha256(raw if name.endswith('.gz') else raw.replace(b'\r\n',b'\n')).hexdigest()==load(p/'records.json')[name]
    return load(p/name)


def conditions():
    table={}
    for care in range(8):
        for val in range(8):
            if val&care!=val:
                continue
            rule=''.join(str(int(bool(val&b))) if b&care else '*' for b in (4,2,1))
            table[rule]={n for n in range(8) if n&care==val}
    assert len(table)==27
    return table


def answer(counts,w,alpha):
    a,b,c=alpha
    if a+sum(b*x+c*x*x for x in counts)>0:
        return max(range(4),key=lambda i:counts[i]*(w[19]+counts[i]*w[20]))


def bags(doc,number,weights):
    questions=doc['questions']
    for j,ep in enumerate(doc['rows']):
        labels={}
        for step,e in enumerate(ep['steps'],1):
            labels[e['item']]=e['receipt']
            kept={}
            for pos in labels:
                ix=pos+number
                if sum(e['read']['coverage'][ix])/2<=.99:
                    continue
                a,b=e['read']['score'][ix]
                kept[pos]=[max(range(4),key=lambda i:u*a[i]+v*b[i]) for u,v in weights]
            for side,(qx,qy,qc) in enumerate(questions[:number]):
                obs={}
                for pos,classes in kept.items():
                    x,y,c=questions[pos+number]
                    code=4*(x==qx)+2*(y==qy)+(c==qc)
                    obs[pos]=(code,classes)
                yield j,step,side,str(qc),obs,labels


def reference(bank,slot):
    available=[k for k in bank if k//3==slot]
    unseen=set(range(4))-{bank[k] for k in available}
    y=unseen.pop() if len(available)==3 and len(unseen)==1 else None
    return sorted(available),y


def verify_fit(fit,rules,params,weights):
    counts=defaultdict(Counter)
    n=Counter()
    errors=defaultdict(Counter)
    for cue in (34,35):
        doc=source('response_1267',f'282000-c{cue}.json.gz')
        for j,step,side,prompt,obs,bank in bags(doc,4,weights):
            n[prompt]+=1
            counts[prompt].update(format(c,'03b') for c,v in obs.values())
            gold=[reference(bank,a)[1] for a in [side,side^1]]
            for name,mask in rules.items():
                hist=[[0]*4 for _ in params]
                for c,values in obs.values():
                    if c in mask:
                        for i,v in enumerate(values):
                            hist[i][v]+=1
                for i,(w,alpha) in enumerate(params):
                    pred=answer(hist[i],w,alpha)
                    for task,y in zip(TASKS,gold,strict=True):
                        errors[str(i+1),task,prompt][name]+=int(pred!=y)
    assert n=={'34':576,'35':576}
    assert set(fit)=={'1','2'}
    for (num,task,prompt),err in errors.items():
        best=min(err.values())
        opts=[r for r,x in err.items() if x==best]
        sizes=[len(rules[r]) for r in opts]
        assert fit[num][task][prompt]==dict(n=n[prompt],support=dict(counts[prompt]),errors=dict(err),best=best,
            short=sorted(r for r in opts if len(rules[r])==max(sizes)),
            long=sorted(r for r in opts if len(rules[r])==min(sizes)))


def audit(root):
    fit=load(root/'fit.json')
    rows=load(root/'decisions.json.gz')
    doc=load(root/'score.json')
    old=source('reader_1269','fit.json')['models']
    new=source('split_1271','fit.json')
    params=[(old['joint'+n]['weights'],new['hard'+n]['full']['coef']) for n in ['1','2']]
    weights=[[log1p(exp(x)) for x in w[16:18]] for w,_ in params]
    rules=conditions()
    verify_fit(fit,rules,params,weights)
    groups=defaultdict(Counter)
    changed=Counter()
    seen=set()
    for seed,layout in product([282000,283000],[34,35]):
        data=source('offset_1272',f'{seed}-c{layout}.json.gz')
        for j,t,side,prompt,obs,bank in bags(data,6,weights):
            key=f'{seed}-{layout}-{j}-{t:02}-{side}'
            assert key not in seen
            seen.add(key)
            row=rows[key]
            other=side+1 if side%2==0 or layout==35 else side-1
            refs=[reference(bank,side),reference(bank,other)]
            if refs[0][1]!=refs[1][1]:
                for a in ('all',str(layout),str(seed)):
                    changed[a]+=1
            for task,(indices,y) in zip(TASKS,refs,strict=True):
                a=row[task]
                kind='incomplete' if len(indices)!=3 else 'conflict' if y is None else 'complete'
                assert a['target']==indices and a['gold']==y and a['kind']==kind
                for i,(w,alpha) in enumerate(params):
                    num=str(i+1)
                    r=fit[num][task][prompt]
                    novel=sorted(k for k,(c,v) in obs.items() if format(c,'03b') not in r['support'])
                    needed=any(k in indices for k in novel)
                    noise=any(k not in indices for k in novel)
                    assert a['novel']==novel and a['essential']==(needed and y is not None)

                    def infer(candidates,close=False):
                        subsets=[sorted(k for k,(code,v) in obs.items() if code in rules[rule] and
                                        (not close or k not in novel)) for rule in candidates]
                        if any(p!=subsets[0] for p in subsets):
                            return None,[],True
                        hist=[0,0,0,0]
                        for k in subsets[0]:
                            hist[obs[k][1][i]]+=1
                        return answer(hist,w,alpha),subsets[0],False

                    p,chosen,tie=infer(r['short'])
                    alternate=fit[num][TASKS[1-TASKS.index(task)]][prompt]['short']
                    result=dict(main=p,indices=chosen,tie=tie,closed=infer(r['short'],True)[0],
                                long=infer(r['long'])[0],switched=infer(alternate)[0],silent=None)
                    assert a[num]==result,(key,num,task)
                    tags=['all',str(layout),f'{seed}-{layout}',kind]
                    if needed:
                        tags.append('useful')
                        if y is not None:
                            tags.append('essential')
                    if noise:
                        tags.append('distractor')
                    for tag in tags:
                        v=groups[f'{num}/{task}/{tag}']
                        v['n']+=1
                        v['tie']+=int(tie)
                        v['extra']+=sum(k not in indices for k in chosen)
                        v['missed']+=sum(k not in chosen for k in indices)
                        for m in MODES:
                            v[m]+=int(result[m]!=y)
    assert len(seen)==6912 and set(rows)==seen
    checks={}
    for num in ['1','2']:
        checks[num+'-fit']=not any(v['best'] for task in fit[num].values() for v in task.values())
        for task,seed,layout in product(TASKS,[282000,283000],[34,35]):
            k=f'{num}/{task}/{seed}-{layout}'
            v=groups[k]
            ok=v['n']==1728 and not any(v[x] for x in ['main','tie','extra','missed'])
            if task=='cross' and layout==35:
                ok=ok and min(v[m] for m in MODES[1:])>0
            checks[k]=ok
        checks[num+'-novel']=min(groups[num+'/native/distractor']['n'],groups[num+'/cross/essential']['n'])>0
    assert doc==dict(groups=groups,different=changed,checks=checks,keep=all(checks.values()))
    print('Verified full predicate search, counterfactual labels, selections, decisions and controls.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
