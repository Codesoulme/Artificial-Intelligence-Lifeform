"""T1227 derived from T1225 score.py. Reconstruct readouts and score all possible completions. Standard library only."""
from pathlib import Path
from itertools import product
from math import exp,isfinite
from hashlib import sha256
import gzip,json,sys
HERE=Path(__file__).resolve().parent
Y=range(4)
CASES=list(product(Y,repeat=3))


def load(p):
    data=p.read_bytes()
    return json.loads(gzip.decompress(data) if p.suffix=='.gz' else data)


def pick(z):
    assert len(z)==4 and all(map(isfinite,z))
    return max(Y,key=z.__getitem__)


def reconstruct(step,i):
    a,b,e,v=(step[k][i] for k in ('before','after','energy','value'))
    mass=sum(v)
    known=sum(e)>.25
    soft=not known and step['scope'][i]>.5 and mass>0
    delta=[y-x for x,y in zip(a,b)]
    z=delta if known else ([-4*x/mass for x in v] if soft else a)
    assert max(abs(x-y) for x,y in zip(z,step['rank'][i],strict=True))<=1e-10
    assert pick(z)==pick(step['rank'][i])
    off=pick(delta if sum(e)>1 else a)
    hard=max((k for k in Y if k!=pick(v)),key=a.__getitem__) if not sum(e)>1 and step['scope'][i]>.5 and mass>0 else off
    return z,off,hard,('seen' if known else 'soft' if soft else 'base')


def condition(root,s,c):
    docs=[load(root/f'{s}-c{c}-p{i+1}/trace.json.gz') for i in (-1,0,16,32,48)]
    ref=load(HERE.parent/'ambiguity_1224/results/anchors.json')
    pool=[r for r in ref if r['seed']==s and r['query'][2]==c]
    q,src=max((r['query'],r['source']) for r in pool)
    ref={r['y']:r for r in pool if r['query']==q and r['source']==src}
    axis=c-34
    items=[]
    for value in ref[0]['order'][:3]:
        item=q.copy();item[axis]=16+8*axis+value;items.append(item)
    assert items[0]==src and len({tuple(x) for x in [*items,q]})==4
    tests=[q,*items,[*q[:2],69-c],*[[16+i//4,24+i%4,32] for i in range(16)]]
    outputs={k:{} for k in ('disabled','same','normal','reverse')}
    prefixes={};pre={};sizes=set()
    for part,d in zip((-1,0,16,32,48),docs):
        assert d['seed']==s and d['cue']==c and d['part']==part and d['items']==items and d['tests']==tests
        assert d['identity']==docs[0]['identity'] and d['spec']==docs[0]['spec']
        for batch in d['batches']:
            mode=batch['mode'];sizes.add(batch['personalBytes'])
            assert batch['gap']<=1e-4
            seq={'same':[0,0,0],'reverse':[0,2,1]}.get(mode,[0,1,2])
            for row in batch['rows']:
                ys=tuple(row['labels']);a=ref[ys[0]]
                assert row['initial']==a['initial'] and len(row['steps'])==3
                prefix=()
                for j,st in enumerate(row['steps']):
                    k=seq[j];assert st['item']==k and st['receipt']==ys[k]
                    assert len(st['rank'])==(21 if j==2 or (mode=='same' and j==0) else 1)
                    for i in range(len(st['rank'])):reconstruct(st,i)
                    if part==-1 and mode=='normal' and len(batch['rows'])==1:
                        assert max(row['matrixGap'][j].values())<=1e-5
                        continue
                    if mode=='disabled':
                        assert row['initial']==st['updated'] and st['before']==st['after']
                        continue
                    if j==0:assert st['updated']==a['updated'] and pick(st['after'][0])==a['native']
                    token=prefix+(k,)
                    score=(pick(st['pre']),pick(st['raw']),pick(st['source']))
                    assert pre.setdefault(token,score)==score
                    prefix+=((k,ys[k]),)
                    result=st['updated'],pick(st['rank'][0])
                    assert prefixes.setdefault(prefix,result)==result
                if part==-1 and mode=='normal':continue
                key=ys if mode in ('normal','reverse') else ys[0]
                if key in outputs[mode]:
                    assert part==-1 and outputs[mode][key]==row['steps']
                    continue
                outputs[mode][key]=row['steps']
    assert len(sizes)==1
    for k,v in outputs.items():assert set(v)==set(CASES if k in ('normal','reverse') else Y)
    return outputs,dict(query=q,items=items,bytes=sizes.pop(),prefixes=len(prefixes),pre=len(pre))


def probability(z):
    a=[exp(v-max(z)) for v in z]
    return [x/sum(a) for x in a]


def summarize(data,meta):
    by={};pairs=[];routes={};damage={}
    for mode in ('normal','reverse'):
        damage[mode]=dict(recall=[0]*3,seen=[0]*3,cross=0,old=0,lost=0,errors=0,offErrors=0)
        routes[mode]=dict(soft=0,seen=0,base=0)
    for ys in CASES:
        normal=data['normal'][ys];st=normal[-1]
        rev=data['reverse'][ys][-1];disabled=data['disabled'][ys[0]][-1]
        wrong=data['normal'][tuple((v+1)%4 for v in ys)][-1]
        z,off,hard,route=reconstruct(st,0)
        ans=dict(one=pick(normal[0]['rank'][0]),two=pick(normal[1]['rank'][0]),three=pick(z),
                 reverse=pick(rev['rank'][0]),disabled=pick(disabled['rank'][0]),
                 same=pick(data['same'][ys[0]][-1]['rank'][0]),wrong=pick(wrong['rank'][0]),
                 native=pick(st['after'][0]),energy=off,scope=hard)
        p=probability(z)
        for mode,step in [('normal',st),('reverse',rev)]:
            d=damage[mode]
            routes[mode][reconstruct(step,0)[3]]+=1
            for i in range(1,4):
                d['recall'][i-1]+=pick(step['rank'][i])==ys[i-1]
                d['seen'][i-1]+=reconstruct(step,i)[3]=='seen'
            for i in range(4,21):
                a=pick(step['rank'][i]);b=pick(disabled['rank'][i])
                assert pick(step['before'][i])==b
                if i==4:d['cross']+=a!=b
                else:
                    truth=(i-5)%4
                    d['old']+=a!=b;d['lost']+=a!=b and b==truth
                    d['errors']+=a!=truth;d['offErrors']+=b!=truth
        pairs.append(dict(labels=ys,choices=ans,prob=p,route=route))
        for y in Y:
            unique=len(set((*ys,y)))==4
            for group,w in [('balanced',29 if unique else 3),('uniform',1),('unique' if unique else 'repeated',1)]:
                d=by.setdefault(group,dict(total=0,hits={k:0 for k in ans},brier=0))
                d['total']+=w
                for k,v in ans.items():d['hits'][k]+=w*(v==y)
                d['brier']+=w*sum((p[i]-(i==y))**2 for i in Y)
    assert [by[k]['total'] for k in ('balanced','uniform','unique','repeated')]==[1392,256,24,232]
    assert all(v==64 for v in by['uniform']['hits'].values())
    consistent=sum(d['choices']['three']==d['choices']['reverse'] for d in pairs)
    a=by['balanced'];hits=a['hits']
    checks={k:(hits['three']-hits[k])*10>=a['total'] for k in ('one','same','disabled','wrong','native')}
    checks.update(brier=a['brier']<.75*a['total'],order=10*consistent>=9*64)
    for mode,d in damage.items():
        checks[mode+'Recall']=min(d['recall'])*10>=9*64
        checks[mode+'Protection']=d['cross']==d['old']==0
    gates={}
    for cut in (.125,.5):
        result={}
        for mode in ('normal','reverse','one','same'):
            repeated=mode in ('one','same')
            steps=data['same' if repeated else mode]
            cur=dict(recall=[0]*(1 if repeated else 3),unseen=0,cross=0,old=0,changed=0,examples=[])
            for key,rows in steps.items():
                row=rows[0 if mode=='one' else -1]
                labels=[key] if repeated else list(key)
                for i,e in enumerate(row['energy']):
                    z0=row['before'][i];z1=row['after'][i]
                    on=sum(e)>2*cut
                    v=row['value'][i]
                    answer=pick([y-x for x,y in zip(z0,z1)]) if on else (v.index(min(v)) if row['scope'][i]>.5 and sum(v)>0 else pick(z0))
                    if cut==.125:assert answer==pick(row['rank'][i])
                    if 1<=i<=len(labels):
                        cur['recall'][i-1]+=answer==labels[i-1]
                    elif i<4:
                        cur['unseen']+=on
                        if on:cur['examples'].append([labels,i,sum(e)/2,answer])
                    else:
                        cur['cross' if i==4 else 'old']+=on
                        cur['changed']+=answer!=pick(z0)
            result[mode]=cur
        gates[str(cut)]=result
    for mode,d in gates['0.125'].items():
        checks[mode+'NoMisuse']=d['unseen']==d['old']==d['cross']==d['changed']==0
        if mode in damage:
            assert d['recall']==damage[mode]['recall']
            checks[mode+'Gain']=sum(d['recall'])-sum(gates['0.5'][mode]['recall'])>=20
        else:checks[mode+'Recall']=d['recall']==[4]
    return dict(**meta,gates=gates,groups=by,consistent=consistent,checks=checks,passed=all(checks.values()),
                routes=routes,damage=damage,pairs=pairs)


def evaluate(root):
    return {f'{s}-{c}':summarize(*condition(root,s,c)) for s in (282000,283000) for c in (34,35)}


def digest(p):
    buf=p.read_bytes()
    return sha256(buf if p.suffix=='.gz' else buf.replace(b'\r\n',b'\n')).hexdigest()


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
    print('Reconstructed',len(doc),'conditions. Passed',sum(r['passed'] for r in doc.values()))
