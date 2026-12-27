"""T1228. Pair the same visible histories before scoring the held out answers."""
import gzip,json,sys,math
from itertools import permutations
from pathlib import Path
from hashlib import sha256
HERE=Path(__file__).resolve().parent
REF=HERE.parent/'holdout_1227/results'
TRIPLES=list(permutations(range(4),3))


def load(p):
    b=p.read_bytes()
    return json.loads(gzip.decompress(b) if p.suffix=='.gz' else b)


def digest(p):
    b=p.read_bytes()
    return sha256(b if p.suffix=='.gz' else b.replace(b'\r\n',b'\n')).hexdigest()


def pick(v):
    assert len(v)==4 and all(map(math.isfinite,v))
    return v.index(max(v))


def readout(st,i):
    a,b,e,u,v=[st[k][i] for k in ('before','after','energy','scope','value')]
    diff=[y-x for x,y in zip(a,b)]
    enabled=sum(e)>.25
    route='personal' if enabled else ('soft' if u>.5 and sum(v)>0 else 'base')
    z=dict(personal=diff,soft=[-4*x/(sum(v) or 1) for x in v],base=a)[route]
    assert max(abs(x-y) for x,y in zip(z,st['rank'][i],strict=True))<=1e-10
    assert pick(z)==pick(st['rank'][i])
    return dict(answer=pick(z),native=pick(b),delta=pick(diff),empty=pick(a),route=route,scope=u>.5)


def single(seed,cue):
    records=load(REF/'records.json');out={}
    for j in (1,17,33,49):
        key=f'{seed}-c{cue}-p{j}/trace.json.gz';file=REF/key
        assert digest(file)==records[key]
        d=load(file)
        for b in d['batches']:
            if b['mode']!='normal':continue
            for r in b['rows']:
                ys=tuple(r['labels'])
                if len(set(ys))!=3:continue
                assert ys not in out
                out[ys]=r
    assert set(out)==set(TRIPLES)
    return out,d


def collect(root,seed):
    ref,old=zip(*(single(seed,c) for c in (34,35)))
    assert old[0]['identity']==old[1]['identity']
    target=[d['tests'][0] for d in old];items=sum((d['items'] for d in old),[])
    tests=[*target,*items,*old[0]['tests'][5:]]
    assert target[0][:2]==target[1][:2] and target[0][2]==34 and target[1][2]==35
    assert tests[8:]==[[16+i//4,24+i%4,32] for i in range(16)]
    pre={};seen={};rows=[];controls=[];sizes=set()
    for cue in (34,35):
        for part in ([-1,0,8,16] if cue==34 else [0,8,16]):
            d=load(root/f'{seed}-c{cue}-p{part+1}/trace.json.gz')
            assert d['identity']==old[0]['identity'] and d['spec']==old[0]['spec']
            order=[0,3,1,4,2,5] if cue==34 else [3,0,4,1,5,2]
            assert d['tests']==tests and d['items']==items and d['order']==order
            assert (d['seed'],d['cue'],d['part'])==(seed,cue,part) and len(d['batches'])==2
            for shift,b in enumerate(d['batches']):
                assert b['gap']<=1e-4 and len(b['rows'])==8
                assert b['enabled']==(part!=-1 or shift==1)
                sizes.add(b['personalBytes'])
                for idx,r in enumerate(b['rows']):
                    a=TRIPLES[max(0,part)+idx];labels=(a,tuple((v+shift)%4 for v in a))
                    controls2=[ref[k][y] for k,y in enumerate(labels)]
                    assert all(r['initial']==v['initial'] for v in controls2)
                    assert len(r['steps'])==6
                    prefix=();aligned=[]
                    for j,st in enumerate(r['steps']):
                        k=order[j];task=k//3
                        assert st['item']==k and st['receipt']==labels[task][k%3]
                        assert len(st['rank'])==(24 if j==5 else 2)
                        pred=[readout(st,i) for i in range(len(st['rank']))]
                        assert all(v==st['value'][0] for v in st['value'])
                        if not b['enabled']:
                            assert st['updated']==r['initial'] and st['before']==st['after'] and all(p['route']=='base' for p in pred)
                            continue
                        if j==0:assert st['updated']==controls2[task]['steps'][0]['updated']
                        token=prefix+(k,);choice=tuple(pick(st[f]) for f in ('pre','raw','source'))
                        assert pre.setdefault(token,choice)==choice
                        prefix+=((k,st['receipt']),)
                        signature=(st['updated'],tuple(p['answer'] for p in pred[:2]))
                        assert seen.setdefault(prefix,signature)==signature
                        aligned.append(pred)
                    if part==-1:
                        if b['enabled']:controls.append(r)
                        continue
                    if cue==34 and part==0 and shift==1:assert r==controls[idx]
                    singlepred=[[readout(v['steps'][-1],i)['answer'] for i in range(4)] for v in controls2]
                    last=aligned[-1];blank=aligned[0][1-(cue-34)]
                    assert all(p['empty']==i%4 for i,p in enumerate(last[8:]))
                    rows.append(dict(first=cue,shift=shift,labels=labels,state=st['updated'],
                         truth=[6-sum(y) for y in labels],single=singlepred,unexposed=blank,
                         targets=last[:2],recall=last[2:8],oldChanged=sum(p['answer']!=p['empty'] for p in last[8:]),
                         oldActive=sum(p['route']!='base' for p in last[8:])))
    assert len(rows)==96 and len(sizes)==1
    return dict(seed=seed,tests=tests,pre=len(pre),prefixes=len(seen),personalBytes=sizes.pop(),rows=rows)


def group(rows):
    assert len(rows)==24
    out={}
    for mode in ('answer','native','delta','empty','single'):
        def choose(r,j):return r['single'][j][0] if mode=='single' else r['targets'][j][mode]
        hits=[sum(choose(r,j)==r['truth'][j] for r in rows) for j in range(2)]
        both=sum(all(choose(r,j)==r['truth'][j] for j in range(2)) for r in rows)
        recall=[sum((r['single'][i//3][i%3+1] if mode=='single' else r['recall'][i][mode])==r['labels'][i//3][i%3] for r in rows) for i in range(6)]
        out[mode]=dict(hits=hits,both=both,recall=recall)
    out['bothSoft']=sum(all(p['route']=='soft' for p in r['targets']) for r in rows)
    out['same']=sum(r['targets'][0]['answer']==r['targets'][1]['answer'] for r in rows)
    for r in rows:
        if all(p['route']=='soft' for p in r['targets']):assert r['targets'][0]['answer']==r['targets'][1]['answer']
    out['scope']=[sum(r['targets'][i]['scope'] for r in rows) for i in range(2)]
    out['falseOpen']=sum(p['route']=='personal' for r in rows for p in r['targets'])
    out['old']=sum(r['oldChanged'] for r in rows);out['oldActive']=sum(r['oldActive'] for r in rows)
    out['noEvidence']=dict(active=sum(r['unexposed']['route']!='base' for r in rows),
                           change=sum(r['unexposed']['answer']!=r['unexposed']['empty'] for r in rows),
                           answered=sum(r['unexposed']['answer'] in range(4) for r in rows))
    out['seen']=[sum(r['recall'][i]['route']=='personal' for r in rows) for i in range(6)]
    out['checks']=dict(target=out['answer']['both']>=22,recall=min(out['answer']['recall'])>=22,
            protection=not out['old']+out['falseOpen'],unexposed=not out['noEvidence']['active']+out['noEvidence']['change'])
    return out


def evaluate(root):
    result={}
    for seed in (282000,283000):
        d=collect(root,seed);groups={};pairs={};stable=[]
        for cue in (34,35):
            for shift in (0,1):
                rows=[r for r in d['rows'] if r['first']==cue and r['shift']==shift]
                groups[f'{cue}-{shift}']=group(rows)
            for fixed in (0,1):
                match=[{r['labels'][fixed]:r for r in d['rows'] if r['first']==cue and r['shift']==v} for v in (0,1)]
                assert set(match[0])==set(match[1])==set(TRIPLES)
                keep=follow=0;other=1-fixed
                for ys in TRIPLES:
                    x,y=[m[ys] for m in match]
                    assert x['truth'][fixed]==y['truth'][fixed] and x['truth'][other]!=y['truth'][other]
                    keep+=x['targets'][fixed]['answer']==y['targets'][fixed]['answer']
                    follow+=all(r['targets'][other]['answer']==r['truth'][other] for r in (x,y))
                pairs[f'{cue}-fix{34+fixed}']=dict(stable=keep,follow=follow,passed=min(keep,follow)>=22)
        for shift in (0,1):
            u,v=[[r for r in d['rows'] if r['first']==cue and r['shift']==shift] for cue in (34,35)]
            assert [r['labels'] for r in u]==[r['labels'] for r in v]
            stable.append(sum(all(x['answer']==y['answer'] for x,y in zip(a['targets'],b['targets'])) for a,b in zip(u,v)))
        d.update(groups=groups,pairs=pairs,orderStable=stable,passed=all(all(g['checks'].values()) for g in groups.values()) and all(p['passed'] for p in pairs.values()))
        result[str(seed)]=d
    return result


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    published=HERE/'results'
    root=Path(sys.argv[2]) if len(sys.argv)>1 else published
    if root==published:
        for k,v in load(root/'records.json').items():assert digest(root/k)==v,k
    doc=evaluate(root)
    if root==published:assert json.loads(json.dumps(doc))==load(root/'score.json')
    else:
        dest=Path(sys.argv[1]);dest.mkdir()
        (dest/'score.json').write_bytes((json.dumps(doc,sort_keys=True,indent=2)+'\n').encode())
    print('Reconstructed',len(doc),'seeds. Passed',sum(r['passed'] for r in doc.values()))
