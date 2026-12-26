"""Second calculation using reverse neighbourhood lookup and direct pairwise differences."""
import sys,json,math,statistics
from pathlib import Path
from signs import ROOT,trace,stop,write


def recount():
    output={};stats={};gates={}
    for s in (282000,283000):
        for c in (34,35):
            for arm in ('cue','constant'):
                stop();doc=trace(f'{s}-{arm}-c{c}')
                data={(tuple(x['question']),x['receipt']):x for batch in doc['batches'] for x in batch['rows']}
                assert len(data)==64
                for field,method in [('after',arm),('disabled',arm+'Off')]:
                    key=f'{s}-{method}-c{c}';rows=[]
                    for x in range(16,20):
                        for z in range(24,28):
                            if (z-x)%4==(0 if s==282000 else 2):continue
                            for y in range(4):
                                u=[x,z,c];row=dict(key=u+[y])
                                for tag,j in [('R',36-c),('U',c-33)]:
                                    q=u.copy();q[j-1]^=2;v=[data[tuple(q),i] for i in range(4)]
                                    assert all(a['queries'][j]==u for a in v)
                                    def gap(a):return min(a[y]-p for i,p in enumerate(a) if i!=y)
                                    def best(a):return max(range(4),key=a.__getitem__)
                                    before=v[y]['frozen'][j];after=v[y][field][j]
                                    dif=[gap(r[field][j])-gap(r['frozen'][j]) for r in v]
                                    d=[a-b for a,b in zip(after,before)]
                                    row[tag]=dict(effect=dif[y],specific=sum(dif[y]-a for a in dif)/3,
                                        old=best(before),winner=best(after),delta=best(d),deltaTied=sorted(d)[2]==max(d),
                                        prior=gap(before),final=gap(after))
                                rows.append(row)
                    output[key]=rows;assert len(rows)==48
                    totals=dict(n=48)
                    for k in ('effect','specific'):
                        a=[r['R'][k] for r in rows];b=[r['U'][k] for r in rows]
                        pos={i for i,x in enumerate(a) if x>1e-5};neg={i for i,x in enumerate(b) if x< -1e-5}
                        push={i for i,x in enumerate(b) if x>1e-5};drop=sum(x< -1e-5 for x in a)
                        totals[k]=dict(up=len(pos),down=len(neg),both=len(pos&neg),rise=len(pos&push),
                            relatedDown=drop,otherUp=len(push),relatedFlat=48-len(pos)-drop,otherFlat=48-len(push)-len(neg),
                            R=statistics.median(a),U=statistics.median(b))
                    def hits(side,label):return {i for i,r in enumerate(rows) if r[side][label]==i%4}
                    a,b=hits('R','winner'),hits('U','winner');r,u=hits('R','delta'),hits('U','delta')
                    old=hits('U','old');up={i for i,v in enumerate(rows) if v['R']['effect']>1e-5}
                    totals.update(passed=len(a-b),related=len(a),repeat=len(b),raisedMiss=len(up-a),priorHeld=len(old&b),
                        acquired=len(b-old),deltaRelated=len(r),deltaOther=len(u),deltaJoint=len(r-u),
                        deltaTies=sum(v['R']['deltaTied'] or v['U']['deltaTied'] for v in rows))
                    stats[key]=totals
            for k in ('effect','specific'):
                n,b,d=(stats[f'{s}-{m}-c{c}'][k]['both'] for m in ('cue','cueOff','constant'))
                gates[f'{s}-c{c}-{k}']=n>=36 and min(n-b,n-d)>=5
    return output,dict(stats=stats,gates=gates,passed=all(gates.values()))


def match(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:match(a[k],b[k])
    elif isinstance(a,list):
        for u,v in zip(a,b,strict=True):match(u,v)
    elif isinstance(a,float):assert math.isclose(a,b,abs_tol=1e-12,rel_tol=0)
    else:assert a==b


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    src=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results';rows,summary=recount()
    for k,x in [('rows',rows),('summary',summary)]:match(x,json.loads((src/(k+'.json')).read_bytes()))
    print('Verified 768 pairs',summary['passed'])
    if len(sys.argv)>2:write(Path(sys.argv[1]),(rows,summary))
