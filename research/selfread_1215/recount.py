"""Independent arithmetic using pairwise class gaps and the distance identity."""
import sys,json,math
from pathlib import Path
from inspect_response import HERE,trace,save


def gap(row,field,j):
    # Six pairwise class differences preserve squared centered distances up to a factor of four.
    x=row[field][j];z=row['frozen'][j]
    a=[x[k]-z[k] for k in range(4)];v=sorted(range(4),key=a.__getitem__)
    def best(u):return max(range(4),key=u.__getitem__)
    return ([a[i]-a[k] for i in range(4) for k in range(i)],
            v[-1] if a[v[-1]]>a[v[-2]] else None,best(z),best(x))


def value(s,q):
    n=math.fsum(x*x for x in s)
    if n<=4e-10:return None
    d=math.fsum((a-b)**2 for a,b in zip(q,s));zero=math.fsum(v*v for v in q)
    r=(n+zero-d)/(2*n)
    assert (r>.5)==(d<zero)
    return r


def recount():
    summary={};output={};tests={}
    for seed in [282000,283000]:
        for c in [34,35]:
            def key(m):return f'{seed}-{m}-c{c}'
            for m in ['cue','constant']:
                doc=trace(key(m))
                db={(tuple(r['question']),r['receipt']):r for b in doc['batches'] for r in b['rows']}
                assert len(db)==64
                for field,label in [('disabled',m+'Off'),('after',m)]:
                    k=key(label);rows=[];output[k]=rows
                    totals=dict.fromkeys(('ordered','split','hit','actual','bothHigh','bothLow','reversed','blocked','held','upOther','same','old','invalid'),0)
                    for (x,y),r in db.items():
                        s,top,*_=gap(r,field,0)
                        if value(s,s) is None:totals['invalid']+=1
                        elif top==y:totals['same']+=1
                        for i in range(3,19):
                            q=gap(r,field,i)[0];v=value(s,q)
                            if v is None or v>.5:totals['old']+=1
                    for a in range(4):
                        for b in range(4):
                            if b==(a+(2 if seed==283000 else 0))%4:continue
                            for y in range(4):
                                x=(16+a,24+b,c)
                                def read(j):
                                    t=list(x);t[j-1]^=2;r=db[tuple(t),y]
                                    assert r['queries'][j]==list(x)
                                    s,i,*_=gap(r,field,0);q,n,h,z=gap(r,field,j)
                                    return dict(source=t,value=value(s,q),selfTop=i,top=n,prior=h,winner=z)
                                u,v=(read(i) for i in ((2,1) if c==34 else (1,2)))
                                lo,hi=v['value'],u['value']
                                flags=dict.fromkeys(('ordered','split','bothHigh','bothLow','reversed'),False)
                                if None not in (lo,hi):
                                    flags['ordered']=lo<hi
                                    region={(False,False):'bothLow',(True,True):'bothHigh',(True,False):'split',(False,True):'reversed'}
                                    flags[region[hi>.5,lo>.5]]=True
                                ok=flags['split'] and all(z==y for z in (u['selfTop'],u['top'],v['selfTop']))
                                actual=(u['winner']==y and v['winner']!=y)
                                flags.update(hit=ok,actual=actual,blocked=ok and not actual,held=v['prior']==y and v['winner']==y,upOther=lo is not None and lo>0)
                                for name,state in flags.items():totals[name]+=int(state)
                                rows.append(dict(key=[*x,y],R=u,U=v,**flags))
                    assert len(rows)==48;summary[k]=totals
            a,b,c0=(summary[key(x)] for x in ('cue','cueOff','constant'))
            tests[key('cue')]=dict(count=a['hit']>=36,lead=min(a['hit']-z['hit'] for z in (b,c0))>=5,
                                    same=a['same']>=39,old=a['old']<=51)
    return output,dict(stats=summary,gates=tests,passed=not any(False in v.values() for v in tests.values()))


def match(x,y):
    if type(x) is dict:
        assert x.keys()==y.keys()
        for k in x:match(x[k],y[k])
    elif type(x) is list:
        for a,b in zip(x,y,strict=True):match(a,b)
    elif type(x) is float:assert math.isclose(x,y,abs_tol=1e-10,rel_tol=0),(x,y)
    else:assert x==y,(x,y)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    folder=Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'results'
    rows,doc=recount()
    for k,r in [('rows',rows),('summary',doc)]:match(r,json.loads((folder/(k+'.json')).read_bytes()))
    print('verified 768 pairs and 16384 old probes',doc['passed'])
    if len(sys.argv)>2:save(Path(sys.argv[1]),rows,doc)
