"""Independent replay of the arithmetic and pairings, with no model imports."""
import argparse,gzip,hashlib,json,math
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
STORE=HERE/'results'
PREV=HERE.parent/'exclusion_1203/results'
MODES=('ordinary','paired','rank')


def load(p):
    raw=p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)


def best(x):
    assert len(x)==4 and all(map(math.isfinite,x))
    return max(range(4),key=x.__getitem__)


def retained(s):
    assert len(s)==16
    return [best(z)==i%4 for i,z in enumerate(s)]


def initial(root,seed):
    base=load(root/f'{seed}-base/train.json');check=load(root/f'{seed}-base/check.json')
    original=load(PREV/f'{seed}-base/train.json')
    assert all(base[k]==original[k] for k in ('finish','old','warm','seed','end','method'))
    assert check['seed']==seed and check['initial']==base['finish'][0] and len(base['warm'])==16
    assert sum(retained(base['old']))==check['old']>=15
    assert len(check['derivatives'])==48 and max(check['derivatives'])<1e-7
    cases=check['trials'];assert [x['receipt'] for x in cases]==list(range(4))
    for case in cases:
        assert len(case['norms'])==5 and all(math.isfinite(x) for x in case['norms'])
        assert case['losses'][1]<=case['losses'][2] and case['alternate']!=case['receipt']
        a,b=case['paired']['scores'][:2];y=case['receipt']
        def odds(z):return z[y]-math.log(sum(math.exp(x) for j,x in enumerate(z) if j!=y))
        extra=math.log1p(math.exp(1-odds(a[1])+odds(b[1])))/3
        assert abs(extra-(case['losses'][2]-case['losses'][1]))<1e-4
    for i,x in enumerate(check['relative']):
        value=math.sqrt(sum(r['norms'][i+3]**2 for r in cases)/sum(r['norms'][i]**2 for r in cases))
        assert abs(x-value)<1e-12 and x>1e-4
    return base


def reconstruct(rows,predictions,mode):
    loss=0.;odds=[];correct=[]
    for i,((s,q,y,z),v) in enumerate(zip(rows,predictions,strict=True)):
        e=[math.exp(t-max(v)) for t in v];den=sum(e);other=sum(x for k,x in enumerate(e) if k!=y)
        if i<2:odds.append(math.log(e[y]/other))
        loss+=math.log(den/(other if i==1 else e[z]))/3
        correct.append(best(v)!=y if i==1 else best(v)==z)
    if mode=='rank':loss+=math.log1p(math.exp(1+odds[1]-odds[0]))/3
    return loss,correct


def history(root,seed,mode,base,limit=96):
    prev=base['finish'];start=retained(base['old']);schedule=[];original=[];seen=set();curve=[];error=0.
    for end in range(24,limit+1,24):
        rec=load(root/f'{seed}-{mode}-s{end}/train.json');old=load(PREV/f'{seed}-exclude-s{end}/train.json')
        assert rec['begin']==prev and rec['sources']==base['sources'] and rec['method']==mode
        assert (rec['seed'],rec['start'],rec['end'])==(seed,end-24,end) and len(rec['records'])==24
        if mode=='ordinary':assert all(rec[k]==old[k] for k in ('begin','finish','old','records'))
        prev=rec['finish'];counts=[0,0,0];total=0
        for r,ref in zip(rec['records'],old['records'],strict=True):
            assert r['step']==len(schedule)+1 and math.isfinite(r['grad'])
            rows=r['rows'];a,b,o=rows;s,q,y,z=a;u,v,t,w=b
            assert a==ref['rows'][0] and o==ref['rows'][2] and t==y==z!=w
            assert q[2]==s[2] and u[2]==v[2] and q[:2]==v[:2]
            assert s[q[2]-34]==q[q[2]-34] and u[v[2]-34]!=v[v[2]-34]
            if mode!='ordinary':assert u[:2]==s[:2] and q[2]+v[2]==69
            seen.update((tuple(q),tuple(v)));schedule.append(rows);original.append(ref['rows'])
            loss,correct=reconstruct(rows,r['prediction'],mode);details=r['detail'];total+=r['loss']
            error=max(error,abs(loss-details['task']),abs(loss+.1*details['source']+.15*sum(details['reconstruct'])-r['loss']))
            for i,x in enumerate(correct):counts[i]+=x
        final=retained(rec['old']);curve.append(dict(end=end,correct=counts,old=sum(final),loss=total/24))
    if limit==96:
        assert len(seen)==8
        for i in range(3):assert Counter(json.dumps(x[i]) for x in schedule)==Counter(json.dumps(x[i]) for x in original)
    assert error<1e-4,error
    return dict(shared=prev[0],before=sum(start),after=sum(final),offlineDamage=sum(x and not y for x,y in zip(start,final)),curve=curve),seen,error


def table(root,seed,mode,c,training):
    data=load(root/f'{seed}-{mode}-c{c}/trace.json.gz');assert data['shared']==training['shared']
    if mode=='ordinary':
        past=load(PREV/f'{seed}-exclude-c{c}/trace.json.gz');past['method']=mode;assert past==data
    assert (data['seed'],data['method'],data['cue'])==(seed,mode,c)
    entries={};errors=[];damage=changes=0;prior={};init=set()
    for i,batch in enumerate(data['batches']):
        assert batch['start']==2*i and len(batch['rows'])==8 and batch['checked']==(i+c)%8 and batch['storage']==131072
        assert 0<=batch['diff']<=1e-4;errors.append(batch['diff'])
        for k,row in enumerate(batch['rows']):
            s=tuple(row['question']);y=row['receipt'];init.add(row['initial']);assert row['updated']!=row['initial']
            assert y==k%4 and s==(16+i//2,24+2*(i%2)+k//4,c)
            assert len(row['queries'])==19 and best(row['prediction'])==best(row['frozen'][0])
            assert max(abs(u-v) for u,v in zip(row['prediction'],row['frozen'][0]))<=1e-4
            for j,(q,u,w) in enumerate(zip(row['queries'],row['frozen'],row['after'],strict=True)):
                q=tuple(q);a,b=best(u),best(w);fixed=prior.setdefault(q,u)
                assert best(fixed)==a and max(abs(x-z) for x,z in zip(fixed,u))<=1e-4
                if j>=3:
                    assert q==(16+(j-3)//4,24+(j-3)%4,32);damage+=a==(j-3)%4!=b
                else:
                    assert q==(s[0]^(2 if j==1 else 0),s[1]^(2 if j==2 else 0),c)
                    assert (s[:2],q[:2],y) not in entries
                    entries[s[:2],q[:2],y]=(a,b);changes+=a!=b
    assert len(entries)==192 and len(init)==1
    return entries,dict(damage=damage,writes=64,answerChanges=changes,bytes=131072,maxDiff=max(errors))


def recount(c,src,seen):
    cases=[];winners=set();groups={k:Counter() for k in ('trained','held')}
    for i in range(16):
        q=(16+i//4,24+i%4);a=(q[0],q[1]^2);b=(q[0]^2,q[1]);held=(*q,c) not in seen
        if c==35:a,b=b,a
        for y in range(4):
            def lookup(tag,v):return [src[tag][s,q,v][1] for s in (a,b)]
            u,v=lookup(c,y);w=lookup(69-c,y);same=src[c][q,q,y][1]
            f,g=[src[c][s,q,y][0] for s in (a,b)];assert f==g
            mismatch=[[z,*lookup(c,z)] for z in range(4) if z!=y]
            won=u==y!=v
            if won and held:winners.add((q,y))
            groups['held' if held else 'trained'].update(n=1,joint=int(won),related=int(u==y),repeat=int(v==y),
                wrong=int(w[0]==y!=w[1]),mismatch=sum(x==y!=z for _,x,z in mismatch),different=int(u!=v),same=int(same==y),frozen=int(f==y!=g))
            cases.append(dict(query=[*q,c],receipt=y,held=held,wrong=w,mismatch=mismatch,supports=[[*a,c],[*b,c]],related=u,other=v,same=same,frozen=f))
    assert groups['held']['n']==48 and groups['trained']['n']==16
    return dict(cases=cases,**{k:dict(v) for k,v in groups.items()}),winners


def verify(root,score):
    results={};errors=[];passed={m:True for m in MODES[1:]}
    for seed in (282000,283000):
        base=initial(root,seed);training={};methods={};sets={}
        for mode in MODES:
            meta,seen,error=history(root,seed,mode,base);errors.append(error);training[mode]=meta
            src={};cues={}
            for c in (34,35):src[c],cues[str(c)]=table(root,seed,mode,c,meta)
            for c in (34,35):
                obj,win=recount(c,src,seen);sets[mode,c]=win;v=cues[str(c)];v.update(obj)
                comp={}
                for ref in MODES[:MODES.index(mode)]:
                    other=sets[ref,c];comp[ref]=dict(added=len(win-other),lost=len(other-win),net=len(win)-len(other))
                v['comparisons']=comp
            both=len(sets[mode,34]&sets[mode,35]);methods[mode]=dict(cues=cues,both=both)
            for cue,v in cues.items():
                h=v['held'];j=h['joint'];gates=dict(transfer=j>=24,frozen=j>=5,wrong=h['wrong']<=j-5,
                    mismatch=h['mismatch']<=j*3-15,selective=h['repeat']+15<=h['related'],same=v['trained']['same']+h['same']>=39,
                    both=both>=12,offline=meta['offlineDamage']==0,online=v['damage']<=51,
                    controls=all(x['net']>=5 for x in v['comparisons'].values()))
                v['gates']=gates
                if mode in passed:passed[mode]=passed[mode] and all(gates.values())
        results[str(seed)]=dict(training=training,methods=methods)
    # The legacy scorer uses tuples for coordinates. Compare its JSON representation.
    assert json.loads(json.dumps(score,allow_nan=False))==dict(results=results,decision=passed)
    return max(errors)


def audit(root):
    sources=load(STORE/'sources.json');records=load(STORE/'records.json');assert len(records)==40
    for name,digest in sources.items():
        path=HERE.parents[1]/name
        if name.startswith('core/') and not path.is_file():path=HERE.parents[1]/'github_core'/name
        buf=path.read_bytes()
        if path.suffix!='.gz':buf=buf.replace(b'\r\n',b'\n')
        assert hashlib.sha256(buf).hexdigest()==digest,name
    for name,digest in records.items():
        buf=(root/name).read_bytes()
        if not name.endswith('.gz'):buf=buf.replace(b'\r\n',b'\n')
        assert hashlib.sha256(buf).hexdigest()==digest,name
    score=load(STORE/'score.json');error=verify(root,score)
    print('Verified 576 training steps, 768 writes, 12 conditions. Max loss error:',error,score['decision'])


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path,default=STORE,nargs='?')
    audit(cli.parse_args().root)
