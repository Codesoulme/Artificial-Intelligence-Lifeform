"""Independent check from text cues, direct proposal counts and sets of votes."""
from pathlib import Path
from collections import Counter
import sys
import gzip
import json
HERE=Path(__file__).resolve().parent


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def semantic(s):
    if any(w in s for w in ('上次','上回','最近一次')):
        return 0
    return int(not any(w in s for w in ('推测','估计','推断')))+1


def check_path(f,policy,items,key,task,addr,n):
    path=f[policy]
    pool=set(range(1089))
    states={}
    trace=[]
    while True:
        if len(trace) in (0,1,4,8):
            states[str(len(trace))]=sorted(pool)
        if len(trace)==n:
            break
        if policy=='fixed':
            i=len(trace)
            v=addr[i%4][0]
        else:
            candidates=[]
            for i,r in enumerate(items):
                counts=Counter(addr[i%4][int(r['votes'][key][j])] for j in pool)
                for v,k in counts.items():
                    if v>=0 and k<len(pool):
                        candidates.append((abs(2*k-len(pool)),i,v))
            if not candidates:
                break
            _,i,v=min(candidates)
        r=items[i]
        yes=addr[i%4][r[task]]==v
        trace.append([i,v,yes])
        pool={j for j in pool if (addr[i%4][int(r['votes'][key][j])]==v)==yes}
    for k in ('1','4','8','end'):
        states.setdefault(k,sorted(pool))
    assert path==dict(trace=trace,states=states)
    return len(trace)


def audit(root):
    sup=read(HERE/'support.json.gz')
    items=sup['items']
    data=read(HERE/'transfer.json.gz')
    fit=read(root/'fit.json')
    out=read(root/'decisions.json.gz')
    score=read(root/'score.json')
    assert len(items)==28 and len(set(r['text'] for r in data+items))==196
    assert Counter(r['part'] for r in data)==dict(say=60,matched=48,new=60)
    assert all(a!=b and c==-1 for a,b,c in sup['distinct'])
    assert all(a==b and c==-1 for a,b,c in sup['equal'])
    known={r['text'].replace('说','提供') for r in items[4:]}
    assert all('方位' not in r['text'] and r['text'].startswith('请说') for r in items[4:])
    models=[k+str(i) for k in ('trained','random') for i in range(3)]
    for r in items+data:
        pair={s[0]:semantic(s) for s in r['text'][:-1].split('，')}
        assert pair=={'请':r['normal'],'勿':r['reverse']} and r['normal']!=r['reverse'],r['text']
        assert set(r['votes'])==set(models)
        assert all(len(v)==1089 and set(v)<=set('012') for v in r['votes'].values())
    for i in range(0,len(data),4):
        group=data[i:i+4]
        x,y=group[0]['text'][:-1].split('，')
        assert x[0]=='请' and y[0]=='勿'
        assert [r['text'][:-1].split('，') for r in group]==[[x,y],[y,x],['请'+y[1:],'勿'+x[1:]],['勿'+x[1:],'请'+y[1:]]]
        part='say' if x.startswith('请说') else 'matched' if group[0]['text'] in known else 'new'
        assert all(r['part']==part and ('方位' in r['text'])==(part!='matched') for r in group)
    checks={}
    names=set()
    for key in models:
        totals=Counter()
        undecided=0
        for task,chars in [('normal','只别'),('reverse','别只')]:
            name=key+'/'+task
            names.add(name)
            f=fit[name]
            length=check_path(f,'active',items,key,task,sup['distinct'],None)
            for policy in ['fixed','equal']:
                check_path(f,policy,items,key,task,sup['equal' if policy=='equal' else 'distinct'],min(8,length))
            def errors(rows):
                return [sum(r['votes'][key][j]!=str(r[task]) for r in rows) for j in range(1089)]
            err=errors(items)
            assert f['supportMin']==min(err) and f['full']==[j for j,v in enumerate(err) if not v]
            assert f['endMismatch']==sorted({err[j] for j in f['active']['states']['end']})
            assert f['manual']==[sup['letters'].index(chars[1])+33*sup['letters'].index(chars[0])]
            transfer=errors(data)
            best=transfer.index(min(transfer))
            parts={k:[i for i,r in enumerate(data) if r['part']==k] for k in ('say','matched','new')}
            assert out[name]['best']==best
            assert out[name]['minimum']=={k:min(errors([data[i] for i in ix])) for k,ix in parts.items()}
            pools={'oracle':[best],'manual':f['manual'],'full':f['full']}
            for policy in ['active','fixed','equal']:
                for k,pool in f[policy]['states'].items():
                    pools[policy+k]=pool
            group=score['groups'][name]
            assert group.keys()==out[name]['modes'].keys()==pools.keys()
            for mode,pool in pools.items():
                votes=[{int(r['votes'][key][j]) for j in pool} for r in data]
                uncertain=[i for i,v in enumerate(votes) if len(v)!=1]
                pred=[min(v) if len(v)==1 else 2 for v in votes]
                assert out[name]['modes'][mode]==dict(pred=pred,unresolved=uncertain)
                if mode=='active8':
                    undecided+=len(uncertain)
                wrong=[i for i,y in enumerate(pred) if y!=data[i][task]]
                totals[mode]+=len(wrong)
                details={}
                for part,ix in parts.items():
                    correct=sum(pred[i]==data[i][task] for i in ix)
                    details[part]=dict(correct=correct,errors=len(ix)-correct,
                        forced=sum(data[i][task]==2 and pred[i]!=2 for i in ix),
                        refused=sum(data[i][task]!=2 and pred[i]==2 for i in ix),
                        unresolved=sum(i in uncertain for i in ix),
                        quartets=sum(all(i not in wrong for i in ix[j:j+4]) for j in range(0,len(ix),4)))
                assert group[mode]==dict(wrong=wrong,errors=len(wrong),parts=details)
        checks[key]=not (totals['active8'] or undecided) and min(totals[k] for k in ('active0','fixed8','equal8'))>0
    assert set(fit)==set(out)==set(score['groups'])==names
    assert score['checks']==checks and score['keep']==all(checks[k] for k in models[:3])
    print('Verified text roles, support splits, feedback, candidate sets, transfer and gate.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
