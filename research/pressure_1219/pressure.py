"""Endpoint loss diagnostic. No training or prediction override."""
import sys,json,math,gzip,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'replay_1218/results'
BOUND=-math.log(3/16)/2


def stop():
    if any((p/'STOP').exists() for p in (HERE,HERE/'results',HERE/'evidence',BASE,BASE.parent,HERE.parent,HERE.parents[1])):
        raise SystemExit('STOP')


def trace(k):
    stop();p=k+'/trace.json.gz';data=(BASE/p).read_bytes()
    assert hashlib.sha256(data).hexdigest()==json.loads((BASE/'records.json').read_bytes())[p]
    return json.loads(gzip.decompress(data))


def save(dest,rows,summary):
    stop()
    if dest:dest.mkdir(parents=True,exist_ok=False)
    for k,v in [('rows',rows),('summary',summary)]:
        raw=(json.dumps(v,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
        if dest:(dest/(k+'.json')).write_bytes(raw)
        else:assert raw==(HERE/'results'/(k+'.json')).read_bytes().replace(b'\r\n',b'\n')
    print('loss diagnostic',summary['passByArm'])


def lse(z):
    a=max(z)
    return a+math.log(sum(math.exp(x-a) for x in z))


def loss(z,y,role):
    return lse(z)-(z[y] if role=='R' else lse(z[:y]+z[y+1:]))


def one(doc,c,field):
    bank={}
    for r in doc['rows']:
        for q,b,a in zip(r['questions'],r['before'],r[field]['scores'],strict=True):
            role='R' if q[c-34]==r['source'][c-34] else 'U'
            data=bank.setdefault(tuple(q),{}).setdefault(role,{})
            assert r['y'] not in data
            data[r['y']]=(b,a)
    assert len(bank)==4
    result=[];gap=0
    for q,data in sorted(bank.items()):
        before=[b for choices in data.values() for b,a in choices.values()]
        assert len(before)==8 and len({b.index(max(b)) for b in before})==1
        gap=max(gap,max(max(xs)-min(xs) for xs in zip(*before)))
        for y in range(4):
            row=dict(key=[*q,y])
            for role in ('R','U'):
                choices=data[role];b,z=choices[y]
                row[role]=dict(real=loss(z,y,role),blank=loss(b,y,role),winner=z.index(max(z)),
                    wrong=sum(loss(v,y,role) for i,(_,v) in choices.items() if i!=y)/3)
            for k in ('real','blank','wrong'):row[k]=(row['R'][k]+row['U'][k])/2
            row['gain']=min(row['blank'],row['wrong'])-row['real']>1e-5
            row['actual']=row['R']['winner']==y!=row['U']['winner']
            result.append(row)
    assert gap<=1e-4 and len(result)==16
    summary=dict(gap=gap,gain=sum(r['gain'] for r in result),actual=sum(r['actual'] for r in result),
                 missed=sum(r['gain'] and not r['actual'] for r in result))
    for role in ('R','U','pair'):
        summary[role]={k:sum((r if role=='pair' else r[role])[k] for r in result)/16 for k in ('real','blank','wrong')}
    p=summary['pair']
    summary['passed']=summary['gain']>=12 and min(p['blank'],p['wrong'],BOUND)-p['real']>=.02
    return result,summary


def run():
    assert abs((loss([0.]*4,0,'R')+loss([0.]*4,0,'U'))/2-BOUND)<1e-12
    stats={};rows={};old=json.loads((BASE/'score.json').read_bytes())['stats']
    for s in (282000,283000):
        for m in ('cue','constant'):
            for c in (34,35):
                doc=trace(f'{s}-{m}-c{c}')
                for lab,f in [(m,'on'),(m+'Off','off')]:
                    k=f'{s}-{lab}-c{c}';rows[k],stats[k]=one(doc,c,f)
                    assert stats[k]['actual']==old[k]['exact']['passed']
    passed={m:all(stats[f'{s}-{m}-c{c}']['passed'] for s in (282000,283000) for c in (34,35))
            for m in ('cue','cueOff','constant','constantOff')}
    return rows,dict(bound=BOUND,stats=stats,passByArm=passed)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    save(Path(sys.argv[1]) if len(sys.argv)>1 else None,*run())
