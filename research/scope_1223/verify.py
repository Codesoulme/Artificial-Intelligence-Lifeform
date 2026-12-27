"""Independent reconstruction of all T1223 decisions from recorded logits and energies."""
from pathlib import Path
from statistics import mean,pstdev
from hashlib import sha256
import json,gzip,math,sys
HERE=Path(__file__).resolve().parent
REF=HERE.parent/'energy_1222/results'
TRAIN=HERE.parent/'projection_1212/results'
MODES=('scoped','anyTask','shifted','native','gatedNative','frozen','ungated','forced','selective','empty')


def load(p):
    buf=p.read_bytes()
    return json.loads(gzip.decompress(buf) if p.suffix=='.gz' else buf)


def normal(p):
    buf=p.read_bytes()
    return buf if p.suffix=='.gz' else buf.replace(b'\r\n',b'\n')


def winner(x):
    assert len(x)==4 and all(map(math.isfinite,x))
    return max(range(4),key=x.__getitem__)


def close(a,b):
    assert winner(a)==winner(b)
    v=max(abs(x-y) for x,y in zip(a,b,strict=True))
    assert v<=1e-4
    return v


def train(root,s,m):
    check=load(root/f'{s}-{m}-check/check.json');fit=check['fit']
    assert max(check['linear'])<=1e-7 and max(*check['task'],check['taskError'],check['valueError'])<=1e-5
    assert check['spec']['dimensions']==[3,3] and check['spec']['sharedBytes']==2*3*(64*64+128)*8
    oldcheck=load(REF/f'{s}-{m}-check/check.json')
    assert all(check[k]==v for k,v in oldcheck.items())
    assert len({check[k] for k in ('initial','updated','swap')})==3
    assert max(check['errors'].values())<=1e-5
    assert min(min(x) for x in check['scales'].values())>0
    logged=[v['rows'] for n in range(24,97,24) for v in load(TRAIN/f'{s}-{m}-s{n}/train.json')['records']]
    inputs=sorted({tuple(r[1]) for b in logged for r in b})
    assert len(logged)==96 and len(inputs)==24 and list(map(list,inputs))==fit['inputs']
    old={tuple(b[2][1]) for b in logged};seen=set(inputs)-old
    assert len(old)==16 and len(seen)==8
    values=sorted(pstdev(t) for t in fit['scores']);assert len(values)==24
    def sums(a):return sum((x-mean(a))**2 for x in a)
    cost,i=min((sums(values[:i])+sums(values[i:]),i) for i in range(1,24))
    lo,hi=mean(values[:i]),mean(values[i:])
    assert i==fit['count']
    assert max(abs(fit[k]-v) for k,v in dict(cost=cost,low=lo,high=hi,threshold=(lo+hi)/2).items())<1e-10
    exact={(tuple(r[0]),tuple(r[1]),r[2]) for b in logged for r in b[:2]}
    assert len(exact)==64
    return check,seen,exact


def recover(root,s,m,c,check,seen,exact):
    name=f'{s}-{m}-c{c}/trace.json.gz'
    doc=load(root/name);prev=load(REF/name)
    assert doc['fit']==check['fit'] and doc['identity']==check['identity']
    assert doc['cue']==prev['cue']==c and prev['identity']==doc['identity'] and doc['spec']==check['spec']
    assert prev['fit']==doc['fit']
    original=[r for b in prev['batches'] for r in b['rows']]
    cut=doc['fit']['threshold'];old=[[16+i//4,24+i%4,32] for i in range(16)]
    result={k:dict(oldBefore=0,oldLost=0,cross=0,same=0) for k in MODES}
    d=dict(value=0,task=0,crossTask=0,oldTask=0,crossMask=0,oldMask=0,unscopedCross=0,
           excluded=0,excludedAny=0,falseMask=0,helped=0,harmed=0)
    bank={};early=triggers=0;errors=[];prior={}
    assert len(doc['batches'])==8 and len(original)==64
    for i,b in enumerate(doc['batches']):
        assert b['start']==2*i and b['checked']==(i+c)%8 and b['bytes']==131072
        assert len(b['rows'])==8 and 0<=b['diff']<=1e-4
        for j,r in enumerate(b['rows']):
            n=8*i+j;ref=original[n]
            a,z,y=16+n//16,24+n//4%4,n%4
            q=[a,z,c]
            assert r['receipt']==y==ref['receipt'] and r['question']==q==ref['question']
            assert r['initial']==ref['initial']!=ref['updated']==r['updated']
            assert r['queries']==[q,[a^2,z,c],[a,z^2,c],*old,[a,z,69-c],[a^1,z,c],[a,z^1,c]]
            assert r['queries']==ref['queries']
            errors.extend([close(r['first'],ref['first']),close(r['first'],r['before'][0])])
            assert all(len(r[k])==22 for k in (*MODES,'mask','scope','value','before','after','energy'))
            for idx,(u,v,e) in enumerate(zip(r['before'],r['after'],r['energy'],strict=True)):
                target=tuple(r['queries'][idx])
                errors.append(close(prior.setdefault(target,u),u))
                errors.extend((close(u,ref['before'][idx]),close(v,ref['after'][idx])))
                assert max(abs(a-b) for a,b in zip(e,ref['energy'][idx],strict=True))<=1e-5
                assert len(e)==2 and all(0<=x<=1+1e-12 for x in e)
                base=winner(u);written=winner(v);diff=winner([b-a for a,b in zip(u,v)])
                use=sum(e)>1;fallback=base if pstdev(u)>cut else -1
                answers=dict(native=written,ungated=diff,frozen=base,empty=fallback,
                    gatedNative=written if use else base,forced=diff if use else base,
                    selective=diff if use else fallback)
                assert all(ref[k][idx]==v for k,v in answers.items())
                scope=r['scope'][idx];value=r['value'][idx];mask=r['mask'][idx]
                assert -1.000001<=scope<=1.000001 and all(0<=x<=1.000001 for x in value) and sum(value)>0
                assert value==r['value'][0] and scope==r['scope'][0 if idx in (0,1,2,20,21) else 19 if idx==19 else 3]
                candidate=winner(value)
                assert mask==(-1 if use or scope<=.5 else candidate)
                def choose(exclude):return max((j for j in range(4) if j!=exclude),key=u.__getitem__)
                answers.update(scoped=choose(mask) if mask>=0 else answers['forced'],
                               shifted=choose((mask+1)%4) if mask>=0 else answers['forced'],
                               anyTask=diff if use else choose(candidate))
                assert all(r[k][idx]==a for k,a in answers.items())
                if idx==0:
                    d['value']+=candidate==y;d['task']+=scope>.5
                if idx==19:
                    d['crossTask']+=scope>.5;d['crossMask']+=mask!=-1
                    d['unscopedCross']+=answers['anyTask']!=answers['forced']
                if 3<=idx<19:
                    d['oldTask']+=scope>.5;d['oldMask']+=mask!=-1
                if idx==0:early+=fallback>=0
                if 3<=idx<19:triggers+=use
                for k,val in answers.items():
                    counts=result[k]
                    if idx==0:counts['same']+=val==y
                    elif idx==19:counts['cross']+=val>=0
                    elif 3<=idx<19:
                        truth=(idx-3)%4
                        counts['oldBefore']+=(fallback if k in ('empty','selective') else base)!=truth
                        counts['oldLost']+=val!=truth
                if idx in (1,2,20,21):
                    bank[tuple(q),target,y]=dict(source=q,energy=e,mask=mask,scope=scope,**answers)
    assert len(bank)==256
    cases=[]
    for i in range(16):
        q=(16+i//4,24+i%4,c)
        for y in range(4):
            for stride in (2,1):
                if stride==1 and q not in seen:continue
                src=[(q[0],q[1]^stride,c),(q[0]^stride,q[1],c)]
                if c==35:src.reverse()
                if stride==1:assert all((a,q,y) in exact for a in src)
                yes,no=[bank[a,q,y] for a in src]
                kind='exact' if stride==1 else 'trained' if q in seen else 'held'
                if kind=='held':
                    d['excluded']+=no['mask']==y;d['excludedAny']+=no['mask']!=-1
                    d['falseMask']+=yes['mask']!=-1
                    d['helped']+=no['scoped']!=y==no['forced']
                    d['harmed']+=no['scoped']==y!=no['forced']
                cases.append(dict(query=list(q),receipt=y,kind=kind,yes=yes,no=no))
                for k in MODES:
                    v=result[k].setdefault(kind,dict(adopt=0,repeat=0,unsupported=0,joint=0))
                    v['adopt']+=yes[k]==y;v['repeat']+=no[k]==y;v['unsupported']+=no[k]!=-1
                    v['joint']+=yes[k]==y and (no[k]<0 if k in ('empty','selective') else no[k]!=y)
    assert len(cases)==80
    return dict(diagnostic=d,modes=result,cases=cases,oldTrigger=triggers,early=early),max(errors)


def verify(root,score):
    signals=passed=True;errs=[];geom=[]
    for s in ('282000','283000'):
        g=score['groups'][s];held={};data={}
        for m in ('constant','cue'):
            inputs=train(root,s,m);geom.extend(inputs[0]['errors'].values())
            for c in (34,35):
                v,err=recover(root,s,m,c,*inputs);errs.append(err)
                data[m,c]=v
                if m=='cue':held[c]=[r for r in v['cases'] if r['kind']=='held']
        def won(r,y):return r['yes']['scoped']==y!=r['no']['scoped']
        both=sum(won(r,r['receipt']) and won(a,a['receipt']) for r,a in zip(held[34],held[35],strict=True))
        assert both==g['both']
        for c in (34,35):
            rows=held[c];wrong=mismatch=0;assert len(rows)==48
            for k,r in enumerate(rows):
                y=k%4;a=held[69-c][k]
                assert a['receipt']==r['receipt']==y and a['query'][:2]==r['query'][:2]
                wrong+=a['no']['scoped']==y!=a['yes']['scoped']
                mismatch+=sum(won(b,y) for b in rows[k-y:k-y+4] if b!=r)
            v=data['cue',c];modes=v['modes'];f=modes['scoped'];u=modes['selective'];h=f['held'];n=h['joint']
            d=v['diagnostic']
            readable=dict(value=64-d['value']<=6,task=64-d['task']<=6,cross=d['crossTask']<=6,
                          old=d['oldTask']<=51,excluded=48-d['excluded']<=5,related=d['falseMask']<=5,
                          crossMask=d['crossMask']<=6,oldMask=d['oldMask']<=51)
            signals=signals and all(readable.values())
            v['readable']=readable
            gate=dict(off=n-modes['forced']['held']['joint']>=5,shift=n-modes['shifted']['held']['joint']>=5,
                      exact=f['exact']['joint']>=8,held=n>=24,native=n-modes['native']['held']['joint']>=5,
                      fixed=n-data['constant',c]['modes']['scoped']['held']['joint']>=5,
                      frozen=n-modes['frozen']['held']['joint']>=5,wrong=n-wrong>=5,mismatch=3*n-mismatch>=15,
                      net=h['adopt']>=15+h['repeat'],same=f['same']>=39,both=both>=12,
                      selective=u['held']['joint']>=36,unsupported=u['held']['unsupported']<=5,
                      cross=u['cross']<=6,early=v['early']<=6,offline=u['oldBefore']+f['oldBefore']==0,
                      online=f['oldLost']<=51 and u['oldLost']<=51,trigger=v['oldTrigger']<=51)
            v.update(wrong=wrong,mismatch=mismatch,gates=gate)
            passed=passed and all(gate.values())
        for (m,c),v in data.items():assert v==g['runs'][m][str(c)]
    assert score['passed']==(signals and passed) and score['behavior']==passed and score['signals']==signals
    return max(errs),max(geom)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    root=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results'
    for k,v in load(HERE/'results/sources.json').items():
        p=HERE.parents[1]/k
        if k.startswith('core/') and not p.is_file():p=HERE.parents[1]/'github_core'/k
        assert sha256(normal(p)).hexdigest()==v,k
    records=load(HERE/'results/records.json');assert len(records)==12
    for k,v in records.items():assert sha256(normal(root/k)).hexdigest()==v,k
    score=load(HERE/'results/score.json')
    print('Verified 512 writes, 11264 queries, 384 held pairs and 128 exact pairs',verify(root,score),'passed',score['passed'])
