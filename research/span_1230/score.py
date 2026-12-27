"""T1230, derived from T1229. Same writes as T1228. Compare both projections with each ablation."""
from pathlib import Path
import runpy,json,sys
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'interleave_1228'
LAST=HERE.parent/'binding_1229'
base=runpy.run_path(str(LAST/'metrics.py'))
load,digest,pick=(base[k] for k in ('load','digest','pick'))
MODES=('previous','original','valueOnly','gateOnly','both','swap')


def predict(st,i,mode):
    gate=mode in ('gateOnly','both','swap')
    evidence=sum(st['fraction'][i])>.25
    assert st['scope'][i]==float(evidence)
    assert st['previousEnergy'][i]==(st['localEnergy'][i] if evidence else [0.,0.])
    assert st['energy'][i]==[float(evidence and sum(st['coverage'][i])>1.98)]*2
    if mode=='previous':
        if sum(st['previousEnergy'][i])>.25:return pick([y-x for x,y in zip(st['before'][i],st['after'][i])])
        v=st['value'][i]
        return v.index(min(v)) if evidence and sum(v)>0 else pick(st['before'][i])
    opened=sum(st['energy' if gate else 'baseEnergy'][i])>.25
    active=evidence if gate else st['baseScope'][i]>.5
    a,b=st['before'][i],st['after'][i]
    j=1-i if mode=='swap' and i<2 else i
    v=st['baseValue' if mode in ('original','gateOnly') else 'value'][j]
    if opened:return pick([y-x for x,y in zip(a,b)])
    if active and sum(v)>0:return v.index(min(v))
    return pick(a)


def compare(root,d,seed):
    records=load(PREV/'results/records.json')
    by={r['state']:r for r in d['rows']};assert len(by)==96
    assert len(list(root.glob(f'{seed}-c*-p*/trace.json.gz')))==7
    spec=None;checks=0;gap=0.
    prior=load(LAST/'results/records.json')
    for file in sorted(root.glob(f'{seed}-c*-p*/trace.json.gz')):
        key=file.relative_to(root).as_posix();ref=PREV/'results'/key
        assert digest(ref)==records[key]
        x,y=load(file),load(ref)
        f=LAST/'results'/key;assert digest(f)==prior[key]
        last=load(f);gap=max(gap,x['pinvGap']);assert gap<=1e-6
        assert x['projection']==last['projection']
        for b0,b1 in zip(x['batches'],last['batches'],strict=True):
            for a0,a1 in zip(b0['rows'],b1['rows'],strict=True):
                for s,z in zip(a0['steps'],a1['steps'],strict=True):
                    for field in ('updated','receipt','item','before','after','scope','value','localEnergy','fraction'):
                        assert s[field]==z[field]
                    assert s['previousEnergy']==z['energy']
                    assert [predict(s,i,'previous') for i in range(len(z['rank']))]==list(map(pick,z['rank']))
        if spec is None:spec=x['projection']
        assert spec==x['projection']
        for k in ('identity','spec','items','tests','order','seed','cue','part'):assert x[k]==y[k]
        for b,c in zip(x['batches'],y['batches'],strict=True):
            for p,q in zip(b['rows'],c['rows'],strict=True):
                assert p['initial']==q['initial']
                for a,z in zip(p['steps'],q['steps'],strict=True):
                    for k in ('receipt','item','updated','raw','source','before','after'):assert a[k]==z[k],k
                    for k in ('energy','scope','value'):assert a['base'+k.capitalize()]==z[k]
                    assert all(predict(a,j,'both')==pick(v) for j,v in enumerate(a['rank']))
                    assert all(predict(a,j,'original')==pick(v) for j,v in enumerate(z['rank']))
                    checks+=1
                if x['part']==-1:continue
                r=by[p['steps'][-1]['updated']]
                st=p['steps'][-1];r['modes']={}
                for m in MODES:
                    r['modes'][m]=[predict(st,j,m) for j in range(24)]
                r['span']=[sum(v)/2 for v in st['coverage']]
                r['dims']=st['dimensions'][0]
                assert all(v==r['dims'] for v in st['dimensions'])
                r['fraction']=[sum(v)/2 for v in st['fraction']]
                r['projected']=st['value'][:2]
    assert checks==672
    for key,grp in d['groups'].items():
        cue,shift=map(int,key.split('-'))
        rows=[r for r in d['rows'] if (r['first'],r['shift'])==(cue,shift)]
        perf={}
        for m in MODES:
            perf[m]=dict(both=sum(r['modes'][m][:2]==r['truth'] for r in rows),
                        recall=sum(sum(x==y for x,y in zip(r['modes'][m][2:8],sum(r['labels'],()))) for r in rows),
                        old=sum(sum(v!=i%4 for i,v in enumerate(r['modes'][m][8:])) for r in rows))
        a=perf['both']['both'];orig=perf['original']['both']
        assert a==grp['answer']['both'] and perf['both']['recall']==sum(grp['answer']['recall'])
        grp['modes']=perf
        if shift:grp['checks'].update(gain=a-orig>=12,swap=a-perf['swap']['both']>=12)
        else:grp['checks'].update(retain=a>=orig-2)
    priorMiss=corrected=extra=priorDelta=oldOpen=noScope=0
    for r in d['rows']:
        for j,y in enumerate(sum(r['labels'],())):
            p=r['modes']['previous'][j+2];q=r['modes']['both'][j+2]
            extra+=p==y and q!=y
            if p!=y and r['recall'][j]['delta']==y:
                priorMiss+=1;corrected+=q==y
            if p!=y and r['recall'][j]['delta']!=y:priorDelta+=1
        oldOpen+=sum(r['span'][i]>.99 and r['fraction'][i]>.125 for i in range(8,24))
        noScope+=sum(x>.99 for x in r['span'][:2]+r['span'][8:])
    d['spanChecks']=dict(missed=priorMiss,corrected=corrected,newErrors=extra,priorDelta=priorDelta,
                         oldOpen=oldOpen,rawFalse=noScope,pinvGap=gap)
    d['passed']=d['passed'] and priorMiss==corrected and extra==oldOpen==0
    d.update(projection=spec,checkedSteps=checks,passed=d['passed'] and all(all(g['checks'].values()) for g in d['groups'].values()))


def evaluate(root):
    doc=base['evaluate'](root)
    for seed,d in doc.items():compare(root,d,seed)
    assert sum(d['spanChecks']['missed'] for d in doc.values())==6 and sum(d['spanChecks']['priorDelta'] for d in doc.values())==4
    return doc


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    root=Path(sys.argv[2]) if len(sys.argv)>1 else HERE/'results'
    if len(sys.argv)==1:
        for k,v in load(root/'records.json').items():assert digest(root/k)==v,k
    doc=evaluate(root)
    if len(sys.argv)==1:assert json.loads(json.dumps(doc))==load(root/'score.json')
    else:
        dest=Path(sys.argv[1]);dest.mkdir()
        (dest/'score.json').write_bytes((json.dumps(doc,sort_keys=True,indent=2)+'\n').encode())
    print('Paired',sum(d['checkedSteps'] for d in doc.values()),'steps. Passed',sum(d['passed'] for d in doc.values()))
