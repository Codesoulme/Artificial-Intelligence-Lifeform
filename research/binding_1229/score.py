"""Same writes as T1228. Compare both projections with each ablation."""
from pathlib import Path
import runpy,json,sys
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'interleave_1228'
base=runpy.run_path(str(HERE/'metrics.py'))
load,digest,pick=(base[k] for k in ('load','digest','pick'))
MODES=('original','valueOnly','gateOnly','both','swap')


def predict(st,i,mode):
    gate=mode in ('gateOnly','both','swap')
    evidence=sum(st['fraction'][i])>.25
    assert st['scope'][i]==float(evidence)
    assert st['energy'][i]==(st['localEnergy'][i] if evidence else [0.,0.])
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
    spec=None;checks=0
    for file in sorted(root.glob(f'{seed}-c*-p*/trace.json.gz')):
        key=file.relative_to(root).as_posix();ref=PREV/'results'/key
        assert digest(ref)==records[key]
        x,y=load(file),load(ref)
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
                r['fraction']=[sum(v)/2 for v in st['fraction'][:8]]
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
    d.update(projection=spec,checkedSteps=checks,passed=d['passed'] and all(all(g['checks'].values()) for g in d['groups'].values()))


def evaluate(root):
    doc=base['evaluate'](root)
    for seed,d in doc.items():compare(root,d,seed)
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
