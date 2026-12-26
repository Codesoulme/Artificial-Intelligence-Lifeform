"""Independent T1221 checks from raw logs. No model or numerical library imports."""
import sys,math,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'context_1217/results'
TRAIN=HERE.parent/'projection_1212/results'
sys.path.insert(0,str(HERE.parent/'cuepool_1210'))
from audit import table,recount,load,equal,best,gap


def normal(p):
    raw=p.read_bytes()
    return raw if p.suffix=='.gz' else raw.replace(b'\r\n',b'\n')


def checks(root,s):
    check=load(root/f'{s}-check/check.json')
    last=load(TRAIN/f'{s}-cue-s96/train.json')
    assert check['identity']==dict(**last['identity'],projection=last['finish'][0])
    seen=set();old=set();errors=[];ends={}
    for n in range(24,97,24):
        for r in load(TRAIN/f'{s}-cue-s{n}/train.json')['records']:
            for j,row in enumerate(r['rows']):(old if j==2 else seen).add(tuple(row[1]))
    assert len(seen)==8 and len(old)==16
    for arm in ('free','protected'):
        info=check['arms'][arm];ends[arm]=info['endpoint']
        assert info['new']==list(map(list,sorted(seen))) and info['old']==list(map(list,sorted(old)))
        assert info['rank']==24==len(info['singular']) and info['linear']<=1e-7 and info['norm']>0
        assert info['singular'][-1]>info['singular'][0]*1e-10
        assert arm=='free' or info['shift']<=1e-7
        for field in ('initial','updated'):assert info['actual'][field]==check['original'][field]
        for direction in info['errors']:
            assert len(direction)==8 and all(len(row)==3 for row in direction)
            errors.extend(v for row in direction for v in row)
    assert len(errors)==96 and 0<=min(errors)<=max(errors)<=1e-7
    assert len({*ends.values(),check['identity']['shared']})==3
    return check,seen,ends,max(errors)


def nll(z,y,negative):
    lse=lambda a:math.log(sum(math.exp(v) for v in a))
    return lse(z)-(lse(z[:y]+z[y+1:]) if negative else z[y])


def risk_and_replay(doc,ref,seen,c):
    old={(tuple(r['question']),r['receipt']):r for b in ref['batches'] for r in b['rows']}
    bank={};trigger=invalid=0;shifts=[];damage=set();span={}
    for batch in doc['batches']:
        for r in batch['rows']:
            q=r['question'];y=r['receipt'];a=old[tuple(q),y]
            assert r['disabled']==a['initial']==r['initial'] and r['updated']==a['updated']
            assert a['queries']==r['queries']
            damage.add(sum(best(v)!=j%4 for j,v in enumerate(r['frozen'][3:])))
            shifts.append(gap(a['frozen'][3:],r['frozen'][3:]))
            if y==0:span[tuple(q)]=[max(v)-min(v) for v in (a['frozen'][0],r['frozen'][0])]
            def diff(i):
                z=[x-y for x,y in zip(r['after'][i],r['frozen'][i],strict=True)]
                return [x-y for j,x in enumerate(z) for y in z[:j]]
            selfchange=diff(0);bad=math.hypot(*selfchange)<=2e-5
            invalid+=bad
            for i in range(3,19):
                v=diff(i)
                trigger+=bad or math.dist(selfchange,v)<math.hypot(*v)
            assert r['near']==[[q[0]^1,q[1],c],[q[0],q[1]^1,c]]
            assert len(r['pre'])==len(r['post'])==2
            bank[tuple(q),y]=r
    rows=[]
    for q in sorted(v for v in seen if v[2]==c):
        for y in range(4):
            item=dict(key=[*q,y])
            for tag,j in [('R',35-c),('U',c-34)]:
                src=list(q);src[j]^=1
                z=bank[tuple(src),y]['post'][j]
                item[tag]=dict(source=src,answer=best(z),loss=nll(z,y,tag=='U'))
            pos=item['R']['answer']==y;neg=item['U']['answer']==y
            item.update(adopted=pos,repeated=neg,passed=pos and not neg);rows.append(item)
    assert len(rows)==16
    v=dict(rows=rows,joint=sum(x['passed'] for x in rows),adopted=sum(x['adopted'] for x in rows),
           repeated=sum(x['repeated'] for x in rows),loss=[sum(x[k]['loss']/16 for x in rows) for k in ('R','U')])
    lost,=damage
    cal=dict(offlineDamage=lost,oldShift=max(shifts))
    for label,count in [('trained',4),('held',12)]:
        pick=[v for q,v in span.items() if (q in seen)==(label=='trained')]
        assert len(pick)==count
        cal[label]=[math.fsum(x[i] for x in pick)/count for i in (0,1)]
    return dict(exact=v,risk=trigger,invalid=invalid,calibration=cal)


def verify(root,score):
    results={};passed=True;errs=[]
    for s in (282000,283000):
        check,seen,ends,e=checks(root,s)
        errs.append(e);methods={};both={};pairs={}
        old={c:load(BASE/f'{s}-cue-c{c}/trace.json.gz') for c in (34,35)}
        src={c:table(BASE,s,'cue',c,check['identity'])[0] for c in old}
        for c in old:_,pairs['start',c]=recount(c,src,seen)
        for m in ('free','protected'):
            cases={};src={};methods[m]=cases
            for c in (34,35):
                doc=load(root/f'{s}-{m}-c{c}/trace.json.gz')
                assert doc['endpoint']==ends[m] and all(doc[k]==v for k,v in check['identity'].items())
                src[c],v=table(root,s,m,c,check['identity'])
                v.update(risk_and_replay(doc,old[c],seen,c));cases[str(c)]=v
            for c in (34,35):
                detail,pairs[m,c]=recount(c,src,seen);cases[str(c)].update(detail)
            both[m]=len(pairs[m,34]&pairs[m,35])
        for c in old:
            v=methods['protected'][str(c)];h=v['held'];p=pairs['protected',c];n=len(p);comparisons={}
            for name in ('start',):
                q=pairs[name,c];comparisons[name]=dict(added=len(p-q),lost=len(q-p),net=n-len(q))
            cal=v["calibration"]
            gates=dict(transfer=n>=24,frozen=n>=5,wrong=h['wrong']<=n-5,mismatch=h['mismatch']<=3*n-15,
                       selective=h['repeat']+15<=h['related'],same=h['same']+v['trained']['same']>=39,
                       both=both['protected']>=12,offline=cal['offlineDamage']==0,
                       oldShift=cal['oldShift']<=1e-4,trainHalf=cal['trained'][1]<=.5*cal['trained'][0],
                       heldHalf=cal['held'][1]<=.5*cal['held'][0],online=v['damage']<=51,
                       controls=all(n>=len(pairs[k,c])+5 for k in comparisons),exact=v['exact']['joint']>=8,risk=v['risk']<=51)
            passed=passed and all(gates.values());v.update(comparisons=comparisons,gates=gates)
        results[str(s)]=dict(methods=methods,both=both)
    equal(results,json.loads(json.dumps(score['results'],allow_nan=False)))
    assert passed==score['passed']
    return max(errs)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    root=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results'
    for name,digest in load(HERE/'results/sources.json').items():
        p=HERE.parents[1]/name
        if name.startswith('core/') and not p.is_file():p=HERE.parents[1]/'github_core'/name
        assert hashlib.sha256(normal(p)).hexdigest()==digest,name
    records=load(HERE/'results/records.json');assert len(records)==10
    for name,digest in records.items():assert hashlib.sha256(normal(root/name)).hexdigest()==digest,name
    data=load(HERE/'results/score.json')
    print('Verified two initializations, 512 writes, 384 held and 128 exact pairs.',verify(root,data),'passed',data['passed'])
