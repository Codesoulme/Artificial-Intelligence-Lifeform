"""Check all six-step histories, four forks and decisions directly from the measured features."""
from pathlib import Path
from collections import Counter, defaultdict
import json, gzip, sys
HERE=Path(__file__).resolve().parent


def read(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def derive(v,slot,receipt):
    active=[]; ans=[]
    for i in range(24):
        scope=sum(v['fraction'][i])/2>.125
        assert scope==bool(v['scope'][i])
        active.append(scope and sum(v['coverage'][i])/2>.99)
        if active[i]:
            x,y=v['score'][i]; f=lambda j:x[j]+y[j]
        elif scope and sum(v['value'][i]):f=lambda j:-v['value'][i][j]
        else:f=lambda j:v['before'][i][j]
        ans.append(max(range(4),key=f))
    targets=[]
    for i in (0,1):
        start=2+3*i; x,y,z=ans[start:start+3]
        ready=bool(v['scope'][i]) and not active[i] and active[start:start+3]==[True]*3
        diff=x!=y and y!=z and x!=z
        targets.append(dict(raw=ans[i],covered=ready,distinct=diff,answer=ans[i] if ready and diff else None))
    x,y=v['score'][2+slot]; avg=list(map(sum,zip(x,y))); a=avg.pop(receipt)
    return dict(state=v['state'],targets=targets,active=active,protected=ans[2:],
        layers=[max(range(4),key=s.__getitem__) for s in (x,y)],margin=(a-max(avg))/2)


def audit(out,features=HERE/'results'):
    rows=read(out/'decisions.json.gz');doc=read(out/'score.json');agg=defaultdict(lambda:defaultdict(Counter))
    names=set();gap=0.;resid=0.
    for path in sorted(features.glob('28*-c*.json.gz')):
        seeds=read(path)
        for batch,folder in [('A','amend_1242'),('B','novel_1245')]:
            src=read(HERE.parent/folder/'results'/path.name)
            for n,(ref,b) in enumerate(zip(src['rows'],seeds[batch],strict=True)):
                group=f"{batch}-{src['seed']}-{src['first']}"; name=f'{group}-{n:02}'
                assert name not in names;names.add(name);r=rows[name];data=b['arms']
                order=ref['steps'][:6]; slot=order[-1]['item']; labels=[s['receipt'] for s in sorted(order,key=lambda s:s['item'])]
                assert r['labels']==labels and r['slot']==slot
                groups=[set(labels[:3]),set(labels[3:])]; d=0 if len(groups[0])==2 else 1
                gold,=set(range(4))-groups[1-d]; assert (d,gold)==(r['conflict'],r['expected'])
                assert data['original']['start']==order[4]['updated']
                assert data['original']['native']==order[5]['native'] and data['original']['read']==ref['before']
                assert {a for a in data}=={'original','clear','both','project'}
                assert len({v['start'] for v in data.values()})==len({v['read']['state'] for v in data.values()})==4
                for a,c in [('original','clear'),('project','both')]:
                    assert data[a]['native']==data[c]['native'] and data[a]['gap']==data[c]['gap']
                for v in b['projection'].values():
                    assert min(v['before'],v['change'],v['den'])>0
                    resid=max(resid,v['after']/v['before'])
                for tag,s in data.items():
                    gap=max(gap,s['gap']);m=derive(s['read'],slot,labels[slot]);assert m==r['arms'][tag]
                    v=m['protected'];o=r['arms']['original'];y=m['targets'][1-d]
                    err={i for i in range(6) if v[i]!=labels[i]};prior={i for i in range(6) if o['protected'][i]!=labels[i]}
                    c=dict(n=1,last=int(slot in err),previous=len(err-{slot}),recovered=len(prior-err),lost=len(err-prior),
                        layer2=int(m['layers'][0]!=labels[slot]),layer4=int(m['layers'][1]!=labels[slot]),warn=len(set(m['layers']))-1,
                        better=int(m['margin']>o['margin']),worse=int(m['margin']<o['margin']),raw=int(y['raw']==gold),
                        right=int(y['answer']==gold),leak=int(m['targets'][d]['answer']!=None),
                        old=sum(i!=j for i,j in zip(v[6:],list(range(4))*4,strict=True)),
                        route=sum(p!=q for p,q in zip(m['active'],[False]*2+[True]*6+[False]*16,strict=True)))
                    for g in ('all',batch,group,'lastConflict' if (slot<3)==(d==0) else 'lastClear'):
                        agg[g][tag].update(c)
    assert names==set(rows) and len(rows)==192 and gap<=1e-6 and resid<=1e-4
    assert doc['cells']=={g:{k:dict(v) for k,v in z.items()} for g,z in agg.items()}
    flags={k:dict(recall=z['last']+z['previous']==0,disagreement=z['warn']<=4,
                  protected=z['right']-z['leak']-z['old']-z['route']==192) for k,z in agg['all'].items()}
    assert doc['checks']==flags and doc['passed']==all(flags['clear'].values())
    print('Audited 192 episodes, 18432 probes. Max momentum and projection residuals',gap,resid)


if __name__=='__main__':
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results',Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'results')
