"""T1238. Apply each policy before looking at receipts or task types."""
import gzip,json,sys,math,runpy,hashlib
from pathlib import Path
from collections import defaultdict
HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'mixed_1234/results'
select=runpy.run_path(str(HERE.parent/'abstain_1233/decision.py'))['select']
METHODS=('base','metric','tail','tailMetric')


def load(p):
    buf=p.read_bytes()
    return json.loads(gzip.decompress(buf) if p.suffix=='.gz' else buf)


def digest(p):
    raw=p.read_bytes()
    return hashlib.sha256(raw if p.suffix=='.gz' else raw.replace(b'\r\n',b'\n')).hexdigest()


def decide(v,scope,personal,initial,classes):
    assert len(v)==4 and all(math.isfinite(x) and 0<=x<=1+1e-10 for x in v)
    if personal:
        z=[(x+y)/2 for x,y in zip(*classes,strict=True)]
    elif scope and sum(v):z=[-4*x/sum(v) for x in v]
    else:z=initial
    gap,actions=select(z,scope,personal,v)
    a,p=actions['gap'];return dict(raw=actions['always'][0],answer=a,p=p,gap=gap)


def row(z,ref,old):
    s=ref['steps'][-1];result={}
    assert z['states']==[ref['initial']]+[q['updated'] for q in ref['steps']]
    for k in METHODS:
        answers=[]
        for j,v in enumerate(z['values'][k]):
            personal=sum(s['energy'][j])>.25;scope=bool(s['scope'][j])
            assert personal==old['active'][j] and personal==(scope and sum(s['coverage'][j])>1.98)
            answers.append(decide(v,scope,personal,s['before'][j],ref['scores32']['whiten'][j]))
        assert len(answers)==24
        if k=='base':
            for a,p in zip(answers[:2],old['targets'],strict=True):
                assert (a['raw'],a['answer'])==(p['raw'],p['answer']) and abs(a['gap']-p['gap'])<=1e-6
        result[k]=dict(targets=answers[:2],protected=[a['answer'] for a in answers[2:]])
    return dict(first=old['first'],mode=old['mode'],number=old['number'],state=s['updated'],arms=result,
                truth=[t['truth'] for t in old['targets']],labels=old['labels'])


def group(rows,k):
    assert len(rows)==24
    data=[(r['arms'][k],r['truth'],r['labels']) for r in rows]
    unique=[(a,y) for d,t,_ in data for a,y in zip(d['targets'],t) if y is not None]
    unknown=[a for d,t,_ in data for a,y in zip(d['targets'],t) if y is None]
    joint=sum(all(a['answer']==y for a,y in zip(d['targets'],t) if y is not None) for d,t,_ in data)
    return dict(joint=joint,n=len(unique),raw=sum(a['raw']==y for a,y in unique),
                right=sum(a['answer']==y for a,y in unique),held=sum(a['answer'] is None for a,y in unique),
                ambiguous=len(unknown),issued=sum(a['answer'] is not None for a in unknown),
                brier=sum(.75+sum((v-.25)**2 for v in a['p']) for a in unknown)/len(unknown) if unknown else None,
                taught=sum(x==y for d,t,l in data for x,y in zip(d['protected'][:6],l,strict=True)),
                old=sum(x==i%4 for d,t,l in data for i,x in enumerate(d['protected'][6:])))


def flips(rows,k):
    idx={(r['first'],r['number'],r['mode']):r['arms'][k]['targets'] for r in rows}
    out={}
    for name in ('other','orderU','orderD'):
        paired=[]
        for j,m in enumerate(('UD','DU')):
            for n in range(24):
                if name=='other':
                    paired.extend((idx[c,n,'UU'][j],idx[c,n,m][j]) for c in (34,35))
                else:
                    for mode in (('UU',m) if name=='orderU' else (m[::-1],)):
                        paired.append((idx[34+j,n,mode][j],idx[35-j,n,mode][j]))
        out[name]=dict(n=len(paired),drop=sum(x['answer'] is not None and y['answer'] is None for x,y in paired),
                       rise=sum(x['answer'] is None and y['answer'] is not None for x,y in paired),
                       raw=sum(x['raw']!=y['raw'] for x,y in paired))
        out[name]['flip']=out[name]['drop']+out[name]['rise']
    return out


def effect(rows,method):
    alt='tail' if method=='base' else 'tailMetric'
    by={}
    for pos in (0,1):
        pairs=[]
        for r in rows:
            j=(r['first']-34)^pos
            if r['truth'][j] is not None:
                pairs.append([(r['arms'][k]['targets'][j],r['truth'][j]) for k in (method,alt)])
        assert len(pairs)==96
        prior=sum(x['answer']==y for (x,y),_ in pairs)
        final=sum(x['answer']==y for _,(x,y) in pairs)
        pairs=[(x,z) for (x,_),(z,_) in pairs]
        rise=sum(x['answer'] is None and y['answer'] is not None for x,y in pairs)
        drop=sum(x['answer'] is not None and y['answer'] is None for x,y in pairs)
        by[('early','late')[pos]]=dict(rise=rise,drop=drop,flip=rise+drop,prior=prior,final=final,
            raw=sum(x['raw']!=y['raw'] for x,y in pairs),
            before=sum(x['answer'] is None for x,y in pairs),after=sum(y['answer'] is None for x,y in pairs))
    return by


def evaluate(root):
    prev=HERE.parent/'separation_1236/results'
    assert digest(prev/'score.json')==load(prev/'records.json')['score.json']
    ref36=load(prev/'score.json')
    dig=load(SRC/'records.json');assert digest(SRC/'score.json')==dig['score.json']
    parent=load(SRC/'score.json');previous=load(HERE.parent/'order_1235/results/score.json')['cells']
    seeds={};steps=0;gaps=[0.,0.,0.,0.]
    for seed,d in parent['seeds'].items():
        idx={(v['first'],v['mode'],v['number']):v for v in d['rows']};rows=[];signature=None;tech=[]
        paths=sorted(root.glob(f'{seed}-*/trace.json.gz'));assert len(paths)==7
        for f in paths:
            key=f.relative_to(root).as_posix();a=load(f);ref=load(SRC/key)
            assert a['source']==dig[key]==digest(SRC/key) and a['identity']==ref['identity']
            if signature is None:signature=a['dual']
            assert signature==a['dual'] and a['bytes']==24576
            for v,u in zip(a['batches'],ref['batches'],strict=True):
                assert v['mode']==u['mode'] and len(v['rows'])==8
                for i,g in enumerate((a['keygap'],v['baseGap'],v['reverseGap'],v['seriesGap'])):
                    assert 0<=g<=(1e-10 if i==3 else 1e-6);gaps[i]=max(gaps[i],g)
                for i,(z,r) in enumerate(zip(v['rows'],u['rows'],strict=True)):
                    assert z['states']==[r['initial']]+[e['updated'] for e in r['steps']];steps+=6
                    if ref['part']==-1:
                        if u['enabled']:tech.append(z)
                        else:assert len(set(z['states']))==1 and not any(x for m in z['values'].values() for q in m for x in q)
                        continue
                    if ref['part']==0 and ref['cue']==34 and v['mode']=='UU':assert z==tech[i]
                    rows.append(row(z,r,idx[ref['cue'],v['mode'],ref['part']+i]))
        assert len(rows)==144
        refindex={(v['first'],v['mode'],v['number']):v for v in ref36['seeds'][seed]['rows']}
        for r in rows:
            old=refindex[r['first'],r['mode'],r['number']]
            assert all(r['arms'][k]==old['arms'][k] for k in ('base','metric'))
        cells={};pairs={}
        for k in METHODS:
            pairs[k]=flips(rows,k);cells[k]={}
            for c in (34,35):
                for mode in ('UU','UD','DU'):
                    cells[k][f'{c}-{mode}']=group([r for r in rows if r['first']==c and r['mode']==mode],k)
        for name,vals in pairs['base'].items():
            assert all(x==previous[f'{name}-{seed}-all'][key] for key,x in vals.items())
        seeds[seed]=dict(rows=rows,cells=cells,pairs=pairs,signature=signature,effect={k:effect(rows,k) for k in ('base','metric')})
    assert len(seeds)==2 and steps==1920
    overall={}
    for k in METHODS:
        cells=[v for d in seeds.values() for v in d['cells'][k].values()]
        totals={f:sum(x[f] for x in cells) for f in cells[0] if f!='brier'}
        totals.update(worst=min(x['joint'] for x in cells),maxIssued=max(x['issued'] for x in cells),
                      worstBrier=max(x['brier'] for x in cells if x['ambiguous']))
        totals['pairs']={name:{f:sum(d['pairs'][k][name][f] for d in seeds.values())
                             for f in ('n','drop','rise','raw','flip')} for name in ('other','orderU','orderD')}
        assert totals['n']==384 and totals['ambiguous']==192
        totals['checks']=dict(other=totals['pairs']['other']['flip']<=10,order=totals['pairs']['orderU']['flip']<=27,
            seeds=all(d['pairs'][k][n]['flip']<=d['pairs']['base'][n]['flip'] for d in seeds.values() for n in ('other','orderU')),
            answer=totals['worst']>=22,raw=totals['raw']>=380,risk=totals['maxIssued']<=1 and totals['worstBrier']<=.76,
            protected=totals['taught']==1728 and totals['old']==4608)
        overall[k]=totals
    actions=[d['effect']['base'] for d in seeds.values()]
    flipsBySeed=[v['early']['flip']+v['late']['flip'] for v in actions]
    direction=all(z['late']['final']>z['late']['prior'] and z['early']['final']>=z['early']['prior'] for z in actions)
    return dict(overall=overall,seeds=seeds,steps=steps,gaps=gaps,passed=direction and all(overall['tail']['checks'].values()),
                material=sum(flipsBySeed)>=20 and min(flipsBySeed)>0,
                direction=direction)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    root=Path(sys.argv[2]) if len(sys.argv)>1 else HERE/'results'
    if len(sys.argv)==1:
        for k,v in load(root/'records.json').items():assert digest(root/k)==v,k
    doc=evaluate(root)
    if len(sys.argv)==1:assert doc==load(root/'score.json')
    else:
        dest=Path(sys.argv[1]);dest.mkdir()
        (dest/'score.json').write_bytes((json.dumps(doc,sort_keys=True,indent=2)+'\n').encode())
    print('Verified',doc['steps'],'steps. Read-only estimate passed',doc['passed'])
