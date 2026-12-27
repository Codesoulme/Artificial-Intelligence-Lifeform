"""T1251: independent per-item reconstruction and aggregate checks."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip,sys,json
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'successive_1250/results'


def read(f):
    return json.loads(gzip.decompress(f.read_bytes()) if f.name.endswith('.gz') else f.read_bytes())


def audit(out):
    raw=read(SOURCE/'decisions.json.gz');ref=read(SOURCE/'score.json')['cells']['all']
    doc=read(out/'score.json');log=read(out/'decisions.json.gz')
    assert len(raw)==864 and raw.keys()==log.keys()
    counts=defaultdict(lambda:defaultdict(Counter))
    for ep in sorted({n[:-2] for n in raw}):
        for tag in ref:
            last={};origin={};damaged=set()
            for t in range(1,10):
                n=ep+'-'+str(t);a=raw[n];b=log[n];x=a['arms'][tag];z=b['by'][tag];i=a['slot'];obs=a['labels'][i]
                assert set(b['by'])==set(ref) and b['slot']==i and b['observed']==obs and z['state']==x['state']
                pred=x['protected'];assert z['current']==(pred[i]!=obs)
                base=[counts[g][tag] for g in ('all',ep.split('-')[0],'step'+str(t),'amend' if t>=7 else 'teach')]
                for c in base:c.update(n=1,current=int(z['current']))
                def group(j):return base+[counts['same' if (j<3)==(i<3) else 'other'][tag]]
                active=sorted(set(last)-{i});assert [u['item'] for u in z['events']]==active
                for u,j in zip(z['events'],active):
                    y=origin[j];assert y==a['labels'][j]
                    before=last[j]==y;now=pred[j]==y;onset=before and not now
                    kind={(True,True):'stable',(False,True):'recover',(False,False):'persistent',
                          (True,False):'recur' if j in damaged else 'first'}[before,now]
                    if not now:damaged.add(j)
                    changed=j in a['priorChanges'];echo=not now and pred[j]==obs
                    assert u==dict(item=j,truth=y,old=last[j],new=pred[j],same=(j<3)==(i<3),kind=kind,copied=echo,revised=changed)
                    for c in group(j):
                        c[kind]+=1;c.update(prior=1,new=int(onset),copied=int(onset and echo),revisedError=int(changed and not now))
                damaged.discard(i);origin[i]=obs;last={j:pred[j] for j in origin}
                targets=[]
                for side,start in enumerate((0,3)):
                    ids=list(range(start,start+3));values={origin.get(j) for j in ids};target=x['targets'][side]
                    if None in values or len(values)<3:assert target['answer']==None;continue
                    gold,=set(range(4))-values;exact=all(last[j]==origin[j] for j in ids)
                    held=target['answer']==None;wrong=not held and target['answer']!=gold;rawbad=target['raw']!=gold
                    targets.append(dict(side=side,correct=exact,kind='held' if held else 'wrong' if wrong else 'ok',
                                        raw=target['raw'],gold=gold,same=(start<3)==(i<3)))
                    for c in group(start):c.update(complete=1,wrong=int(wrong),held=int(held),cleanWrong=int(exact and wrong),
                        cleanHeld=int(exact and held),rawWrong=int(rawbad),cleanRawWrong=int(exact and rawbad))
                assert targets==z['targets']
    assert doc['cells'].keys()==counts.keys()
    for g,v in counts.items():
        assert set(v)==set(doc['cells'][g])==set(ref)
        for k,c in v.items():assert c==Counter(doc['cells'][g][k])
    for k,c in counts['all'].items():
        a=ref[k];assert c['current']==a['last'] and c['new']+c['persistent']==a['previous']
        assert c['held']==a['held'] and c['wrong']+c['held']==a['completeErr'] and c['rawWrong']==a['rawErr']
        assert c['complete']==a['complete'] and c['prior']==a['prior'] and c['revisedError']==a['forgot']
    assert doc['cross']==bool(counts['other']['clear_local']['new'])
    assert doc['independentRank']==bool(counts['all']['clear_local']['cleanWrong'])
    print('Audited 11520 earlier-item transitions and 3008 answerable targets')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
