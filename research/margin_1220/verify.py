"""Independent T1220 checks from raw logs. No model or numerical library imports."""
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
    data=load(root/f'{s}-check/check.json');errors=[];scalar=data['scalar']
    assert len(scalar)==12 and max(scalar)<=1e-7
    for t,c in zip(data['trials'],[34,35],strict=True):
        assert t['cue']==t['rows'][0][1][2]==c
        a,b=t['arms']['original'],t['arms']['margin']
        assert a['signature']==t['reference'] and a['grad']==t['referenceGrad']!=b['grad']
        for k in ('state','scores','keys'):assert a['signature'][k]==b['signature'][k]==t['future'][k]
        assert t['native'][2]==t['reference']['scores'][2]
        for x,y in zip(t['native'],t['reference']['scores'],strict=True):assert x[0]==y[0]
        for method in (a,b):
            assert method['simulated']!=data['identity']['projection']
            for layer in ('m2','m4'):
                g,r=method['tests'][layer]
                assert g['norm']>=1e-8 and abs(g['norm']-g['target'])<1e-12
                for d in (g,r):
                    lo,hi=d['loss'];err=abs((hi-lo)/2e-5-d['target'])
                    assert err==d['error']<=1e-7;errors.append(err)
    assert len(errors)==16
    return data,max(errors),max(scalar)


def nll(z,y,negative):
    lse=lambda a:math.log(sum(math.exp(v) for v in a))
    return lse(z)-(lse(z[:y]+z[y+1:]) if negative else z[y])


def training(root,s,check):
    ident=check['identity'];last=load(TRAIN/f'{s}-cue-s96/train.json')
    assert ident==dict(**last['identity'],projection=last['finish'][0])
    history={};ends={};errors=[];seen=set()
    for m in ('original','margin'):
        prev=None;recs=[]
        for i in (24,48,72,96):
            a=load(root/f'{s}-{m}-s{i}/train.json')
            known=load(TRAIN/f'{s}-cue-s{i}/train.json')['records']
            assert (a['end'],a['start'],a['arm'],a['identity'])==(i,i-24,m,ident)
            if prev is None:
                assert a['begin'][0]==ident['projection'] and a['begin'][1]==a['begin'][2]
                if m=='original':origin=a['begin']
                else:assert a['begin']==origin
            else:assert prev==a['begin']
            before=a['begin'][0]
            for r,k in zip(a['records'],known,strict=True):
                assert r['rows']==k['rows'] and r['step']==len(recs)+1
                assert r['before']==before!=r['after'] and math.isfinite(r['norm']) and r['norm']>0
                before=r['after'];total=0
                for j,((q,t,y,z),v) in enumerate(zip(r['rows'],r['scores'],strict=True)):
                    if j<2:seen.add(tuple(t))
                    u=v[1]
                    if j==2 or m=='original':loss=nll(u,y if j==1 else z,j==1)
                    else:
                        d=min(u[y]-b for i0,b in enumerate(u) if i0!=y)
                        loss=math.log1p(math.exp(d if j==1 else -d))
                    total+=loss/3
                detail=r['detail'];errors.extend((abs(total-detail['task']),abs(total+.1*detail['source']+.15*sum(detail['reconstruct'])-r['loss'])))
                recs.append(r)
            assert before==a['finish'][0];prev=a['finish']
        assert len(recs)==96
        first=next(x for x in check['trials'] if x['step']==1)['arms'][m]
        assert recs[0]['scores']==first['signature']['scores'] and recs[0]['grad']==first['grad'] and recs[0]['after']==first['simulated']
        history[m]=recs;ends[m]=prev[0]
    for a,b in zip(history['original'],history['margin'],strict=True):
        assert all(a[k]==b[k] for k in ('keys','state','rows','step'))
        assert a['scores'][2]==b['scores'][2]
        assert all(x[0]==y[0] for x,y in zip(a['scores'],b['scores'],strict=True))
    assert max(errors)<=1e-4 and len(seen)==8
    return seen,ends,max(errors)


def risk_and_replay(doc,ref,seen,c):
    old={(tuple(r['question']),r['receipt']):r for b in ref['batches'] for r in b['rows']}
    bank={};trigger=invalid=0
    for batch in doc['batches']:
        for r in batch['rows']:
            q=r['question'];y=r['receipt'];a=old[tuple(q),y]
            assert r['disabled']==a['initial']==r['initial'] and r['updated']==a['updated']
            assert all(best(v)==i%4 for i,v in enumerate(r['frozen'][3:]))
            for k in ('prediction','frozen'):
                assert gap(a[k],r[k])<=1e-4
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
    return dict(exact=v,risk=trigger,invalid=invalid)


def verify(root,score):
    results={};passed=True;errs=[]
    for s in (282000,283000):
        check,a,b=checks(root,s);seen,ends,e=training(root,s,check)
        errs.append((a,b,e));methods={};both={};pairs={}
        old={c:load(BASE/f'{s}-cue-c{c}/trace.json.gz') for c in (34,35)}
        src={c:table(BASE,s,'cue',c,check['identity'])[0] for c in old}
        for c in old:_,pairs['start',c]=recount(c,src,seen)
        for m in ('original','margin'):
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
            v=methods['margin'][str(c)];h=v['held'];p=pairs['margin',c];n=len(p);comparisons={}
            for name in ('start','original'):
                q=pairs[name,c];comparisons[name]=dict(added=len(p-q),lost=len(q-p),net=n-len(q))
            gates=dict(transfer=n>=24,frozen=n>=5,wrong=h['wrong']<=n-5,mismatch=h['mismatch']<=3*n-15,
                       selective=h['repeat']+15<=h['related'],same=h['same']+v['trained']['same']>=39,
                       both=both['margin']>=12,offline=True,online=v['damage']<=51,
                       controls=all(n>=len(pairs[k,c])+5 for k in comparisons),exact=v['exact']['joint']>=8,risk=v['risk']<=51)
            passed=passed and all(gates.values());v.update(comparisons=comparisons,gates=gates)
        results[str(s)]=dict(methods=methods,both=both)
    equal(results,json.loads(json.dumps(score['results'],allow_nan=False)))
    assert passed==score['passed']
    return tuple(map(max,zip(*errs)))


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    root=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results'
    for name,digest in load(HERE/'results/sources.json').items():
        p=HERE.parents[1]/name
        if name.startswith('core/') and not p.is_file():p=HERE.parents[1]/'github_core'/name
        assert hashlib.sha256(normal(p)).hexdigest()==digest,name
    records=load(HERE/'results/records.json');assert len(records)==26
    for name,digest in records.items():assert hashlib.sha256(normal(root/name)).hexdigest()==digest,name
    data=load(HERE/'results/score.json')
    print('Verified 384 steps, 512 writes, 384 held and 128 exact pairs.',verify(root,data),'passed',data['passed'])
