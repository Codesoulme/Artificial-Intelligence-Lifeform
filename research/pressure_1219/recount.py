"""Reverse lookup and probability-based recalculation for T1219."""
import json,math,sys,statistics
from pathlib import Path
from pressure import trace,save,HERE


def probability(z,y):
    v=[math.exp(a-max(z)) for a in z]
    return v[y]/math.fsum(v)


def recount():
    bound=-(math.log(.25)+math.log(.75))/2
    stats={};rows={};passed={}
    for arm in ('cue','cueOff','constant','constantOff'):
        m=arm.removesuffix('Off');f='on' if arm==m else 'off';passed[arm]=True
        for s in (282000,283000):
            for c in (34,35):
                key=f'{s}-{arm}-c{c}'
                doc=trace(f'{s}-{m}-c{c}')
                db={(tuple(x['source']),x['y']):x for x in doc['rows']}
                assert len(db)==16
                cells=[];gap=0
                for i in range(4):
                    q=[16+i,24+(i+2*(s==283000))%4,c];initial=[]
                    for y in range(4):
                        item=dict(key=q+[y])
                        for tag,j in [('R',35-c),('U',c-34)]:
                            source=q.copy();source[j]^=1
                            data=[]
                            for a in range(4):
                                r=db[tuple(source),a];pos=r['questions'].index(q)
                                b=r['before'][pos];z=r[f]['scores'][pos]
                                data.append((b,z))
                            before,after=data[y];initial.append(before)
                            def nll(z):
                                p=probability(z,y)
                                return -math.log(p if tag=='R' else 1-p)
                            item[tag]=dict(winner=max(range(4),key=after.__getitem__),real=nll(after),blank=nll(before),
                                           wrong=statistics.mean(nll(data[a][1]) for a in range(4) if a!=y))
                        for k in ('real','blank','wrong'):
                            item[k]=statistics.mean(item[d][k] for d in ('U','R'))
                        item['actual']=item['R']['winner']==y and item['U']['winner']!=y
                        item['gain']=all(item[d]-item['real']>1e-5 for d in ('blank','wrong'))
                        cells.append(item)
                    gap=max(gap,max(abs(x-y) for a in initial for b in initial for x,y in zip(a,b)))
                    assert gap<=1e-4 and len({max(range(4),key=x.__getitem__) for x in initial})==1
                rows[key]=cells
                a={i for i,r in enumerate(cells) if r['gain']};b={i for i,r in enumerate(cells) if r['actual']}
                v=dict(gap=gap,gain=len(a),actual=len(b),missed=len(a-b))
                for tag in ('pair','R','U'):
                    values=cells if tag=='pair' else [x[tag] for x in cells]
                    v[tag]={k:math.fsum(x[k] for x in values)/len(values) for k in ('real','blank','wrong')}
                p=v['pair'];v['passed']=len(a)>=12 and all(x-p['real']>=.02 for x in (p['wrong'],p['blank'],bound))
                stats[key]=v;passed[arm]&=v['passed']
    return rows,dict(bound=bound,stats=stats,passByArm=passed)


def match(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:match(a[k],b[k])
    elif isinstance(a,list):
        for x,y in zip(a,b,strict=True):match(x,y)
    elif isinstance(a,float):assert abs(a-b)<1e-12
    else:assert a==b


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    src=Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'results'
    rows,doc=recount()
    for k,x in [('rows',rows),('summary',doc)]:match(x,json.loads((src/(k+'.json')).read_bytes()))
    print('verified 256 pair losses and 768 alternatives')
    if len(sys.argv)>2:save(Path(sys.argv[1]),rows,doc)
