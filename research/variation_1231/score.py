"""Score unique targets separately from genuinely underdetermined completions."""
import json,gzip,random,math,sys
from pathlib import Path
from hashlib import sha256
from itertools import permutations
HERE=Path(__file__).resolve().parent
MODES=('unique','duplicate','replay')


def load(p):
    b=p.read_bytes();return json.loads(gzip.decompress(b) if p.suffix=='.gz' else b)


def digest(p):
    b=p.read_bytes();return sha256(b if p.suffix=='.gz' else b.replace(b'\r\n',b'\n')).hexdigest()


def winner(a):
    assert len(a)==4 and all(map(math.isfinite,a))
    return a.index(max(a))


def recover(st,j):
    a,b=st['before'][j],st['after'][j]
    delta=[y-x for x,y in zip(a,b)]
    evidence=sum(st['fraction'][j])>.25
    span=sum(st['coverage'][j])/2
    old=sum(st['previousEnergy'][j])>.25
    enabled=evidence and span>.99
    assert st['energy'][j]==[float(enabled)]*2 and st['scope'][j]==float(evidence)
    def scores(on,i):
        v=st['value'][i]
        return delta if on else ([-4*x/sum(v) for x in v] if evidence and sum(v) else a)
    z=scores(enabled,j)
    assert max(abs(x-y) for x,y in zip(z,st['rank'][j],strict=True))<1e-9
    w=[math.exp(x-max(z)) for x in z];p=[x/sum(w) for x in w]
    return dict(candidate=winner(z),previous=winner(scores(old,j)),native=winner(b),empty=winner(a),
                delta=winner(delta),swap=winner(scores(enabled,1-j if j<2 else j)),active=enabled,
                evidence=evidence,coverage=span,p=p)


def pairs():
    a=list(permutations(range(4),3));b=a.copy();rng=random.Random(123100)
    while True:
        rng.shuffle(b)
        if all(y not in (x,tuple((u+1)%4 for u in x)) for x,y in zip(a,b)):return list(zip(a,b))


def collect(root,seed):
    old=load(HERE.parent/'span_1230/results/score.json')[str(seed)]
    expected=pairs();prefix={};blind={};cases=[];check=[];spec=None
    for cue in (34,35):
        for part in ((-1,0,8,16) if cue==34 else (0,8,16)):
            d=load(root/f'{seed}-c{cue}-p{part+1}/trace.json.gz')
            assert d['projection']==old['projection'] and d['pinvGap']<=1e-6
            if spec is None:spec=d['identity']
            assert spec==d['identity'] and (seed,cue,part)==(d['seed'],d['cue'],d['part'])
            tests=[[17,24,34],[17,24,35],[19,24,34],[16,24,34],[18,24,34],[17,26,35],[17,25,35],[17,27,35]]
            assert d['tests']==tests+[[16+i//4,24+i%4,32] for i in range(16)] and tests[2:]==d['items']
            for mode,b in zip(('disabled','unique') if part==-1 else MODES,d['batches'],strict=True):
                assert mode==b['mode'] and len(b['rows'])==8 and b['gap']<=1e-4 and b['personalBytes']==131072
                order=[0,3,1,4,2,5] if mode!='replay' else [0,3,1,4,0,3]
                if cue==35:order=[i for a,b0 in zip(order[::2],order[1::2]) for i in (b0,a)]
                assert b['order']==order
                for i,row in enumerate(b['rows']):
                    number=max(part,0)+i;a,y=expected[number]
                    ys=list(a+y)
                    if mode=='duplicate':ys[2]=ys[0];ys[5]=ys[3]
                    if mode=='replay':ys[2]=ys[5]=None
                    hist=();assert len(row['steps'])==6
                    for k,st in zip(order,row['steps']):
                        assert st['item']==k and st['receipt']==ys[k]
                        rec=[recover(st,j) for j in range(24 if len(hist)==5 else 2)]
                        if mode=='disabled':
                            assert st['updated']==row['initial'] and st['before']==st['after']
                            hist+=((k,ys[k]),);continue
                        pre=tuple(winner(st[f]) for f in ('pre','raw','source'))
                        assert blind.setdefault((hist,k),pre)==pre
                        hist+=((k,ys[k]),)
                        post=st['updated'],rec[0]['candidate'],rec[1]['candidate']
                        assert prefix.setdefault(hist,post)==post
                        if len(hist)==1:blank=rec[35-cue]
                    if part==-1:
                        if mode=='unique':check.append(row)
                        continue
                    if mode=='unique' and cue==34 and part==0:assert check[i]==row
                    assert all(r['empty']==j%4 for j,r in enumerate(rec[8:]))
                    truth=[6-sum(v) for v in (a,y)] if mode=='unique' else [None,None]
                    cases.append(dict(first=cue,mode=mode,number=number,state=st['updated'],truth=truth,
                              labels=ys,rank=st['dimensions'][0],pred=rec[:8],blank=blank,
                              old=sum(v['candidate']!=v['empty'] for v in rec[8:]),
                              oldOpen=sum(v['active'] for v in rec[8:])))
    assert len(cases)==144
    return dict(seed=seed,identity=spec,cases=cases,prefixes=len(prefix),pre=len(blind))


def group(rows,mode):
    assert [r['number'] for r in rows]==list(range(24))
    taught=[i for i,v in enumerate(rows[0]['labels']) if v is not None]
    unseen=[0,1]+([4,7] if mode=='replay' else [])
    unexposed=[r['blank'] for r in rows]
    all_u=[r['pred'][j] for r in rows for j in unseen]
    d=dict(unseen=len(all_u),falseOpen=sum(v['active'] for v in all_u),
           old=sum(r['old'] for r in rows),oldOpen=sum(r['oldOpen'] for r in rows),
           blankChange=sum(v['candidate']!=v['empty'] for v in unexposed),
           blankActive=sum(v['evidence'] for v in unexposed),
           rank=sorted({tuple(r['rank']) for r in rows}),
           high=max(v['coverage'] for v in all_u),low=min(r['pred'][j+2]['coverage'] for r in rows for j in taught))
    for field in ('candidate','previous','empty','native','delta','swap'):
        recall=[sum(r['pred'][i+2][field]==r['labels'][i] for r in rows) for i in taught]
        d[field]=dict(recall=recall)
        if mode=='unique':
            correct=[r for r in rows if [p[field] for p in r['pred'][:2]]==r['truth']]
            d[field].update(both=len(correct),different=sum(r['truth'][0]!=r['truth'][1] for r in correct))
    checks=dict(recall=min(d['candidate']['recall'])>=22,old=d['old']==d['oldOpen']==0,
                novel=d['falseOpen']==0,blank=d['blankChange']==d['blankActive']==0)
    if mode=='unique':
        d['different']=sum(r['truth'][0]!=r['truth'][1] for r in rows)
        checks.update(joint=d['candidate']['both']>=22,swap=2*(d['candidate']['different']-d['swap']['different'])>=d['different'])
    else:
        d['brier']=sum(.75+sum((x-.25)**2 for x in v['p']) for v in all_u)/len(all_u)
        d['confidence']=sum(max(v['p']) for v in all_u)/len(all_u)
        checks['uncertainty']=d['brier']<=.76
    d['checks']=checks
    return d


def evaluate(root):
    doc={}
    for seed in (282000,283000):
        d=collect(root,seed);groups={}
        for mode in MODES:
            a,b=[[r for r in d['cases'] if r['mode']==mode and r['first']==c] for c in (34,35)]
            stable=sum(all(x['candidate']==y['candidate'] for x,y in zip(r['pred'][:2],s['pred'][:2])) for r,s in zip(a,b))
            for cue,rows in [(34,a),(35,b)]:
                g=group(rows,mode);g['stable']=stable
                if mode=='unique':g['checks']['order']=stable>=22
                groups[f'{cue}-{mode}']=g
        d.update(groups=groups,passed=all(all(g['checks'].values()) for g in groups.values()))
        doc[str(seed)]=d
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
    print('Checked 288 episodes. Seeds passed',sum(x['passed'] for x in doc.values()))
