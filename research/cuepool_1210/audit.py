"""Independent replay of the arithmetic and pairings, with no model imports."""
import argparse,gzip,hashlib,json,math
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
STORE=HERE/'results'
PREV=HERE.parent/'exclusion_1203/results'
MODES=('exclude','constant','half','reverse','cue')


def load(p):
    raw=p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)


def best(x):
    assert len(x)==4 and all(map(math.isfinite,x))
    return max(range(4),key=x.__getitem__)


def retained(s):
    assert len(s)==16
    return [best(z)==i%4 for i,z in enumerate(s)]


def gap(a,b):
    def flat(x):
        if isinstance(x,list):
            for item in x:yield from flat(item)
        else:yield x
    return max(abs(x-y) for x,y in zip(flat(a),flat(b),strict=True))


def checks(root,seed,steps,shared):
    doc=load(root/f'{seed}-check/check.json');assert doc['seed']==seed and doc['shared']==shared
    errors=[]
    for cue,trial in zip((34,35),doc['trials'],strict=True):
        s=next(r for r in steps if r['rows'][0][1][2]==cue);assert (trial['rows'],trial['cue'],trial['step'])==(s['rows'],cue,s['step'])
        assert trial['alternate'] not in s['rows'][1][2:]
        assert trial['arms']['cue']['original']==trial['arms']['constant']['original']
        for arm in ('cue','constant'):
            a=trial['arms'][arm];orig=a['original'];scores=orig['scores'];single=[row[:1] for row in scores]
            assert a['grad'][0]==a['grad'][1] and orig==a['alternate'] and a['initial']==a['off']!=orig['state']
            assert a['changed']['state']!=orig['state']==a['future']['state'] and scores==a['future']['scores']
            assert [v[0] for v in a['changed']['scores']]==[v[0] for v in scores] and a['changed']['scores']!=scores
            assert max(a['keyErrors'])<1e-5 and max(a['gaps'])<=1e-4 and a['residual']<=1e-4
            for u,v in ((single,a['blind']),(a['native1'],a['blind']),(a['native0'],a['source0'])):
                assert gap(u,v)<=1e-4 and [best(x[0]) for x in u]==[best(x[0]) for x in v]
            assert abs(a['cross']-gap(single,a['source0']))<=1e-7 and abs(a['sourceGap']-gap(a['native0'],a['native1']))<=1e-7
            if seed==282000 and cue==34:assert min(a['cross'],a['sourceGap'])>1e-4
            assert a['norm']>=1e-8 and abs(a['derivatives'][0]['analytic']-a['norm'])<1e-12
            for r in a['derivatives']:
                lo,hi=r['samples'];err=abs((hi-lo)/2e-5-r['analytic']);assert err==r['error']<=1e-7;errors.append(err)
    assert len(errors)==8
    return max(errors)


def history(root,seed):
    base=load(PREV/f'{seed}-exclude-s96/train.json');shared=base['finish'][0];assert all(retained(base['old']))
    steps=sum([load(PREV/f'{seed}-exclude-s{j}/train.json')['records'] for j in (24,48,72,96)],[])
    d=checks(root,seed,steps,shared);seen={tuple(r['rows'][0][1]) for r in steps};assert len(seen)==8
    train={};errs=[]
    for arm in ('cue','constant'):
        stages=[];before=hashlib.sha256(b'w'+bytes(512)).hexdigest()
        prev=hashlib.sha256(b''.join(k+bytes(512) for k in (b'm',b'v',b'w'))).hexdigest()
        for end in (24,48,72,96):
            r=load(root/f'{seed}-{arm}-s{end}/train.json');assert r['begin']==prev and r['shared']==shared
            assert (r['arm'],r['seed'],r['end'],r['start'])==(arm,seed,end,end-24)
            prev=r['finish'];tally=0;alpha={'34':[],'35':[]};losses=[];grads=[]
            for j,(x,y) in enumerate(zip(r['records'],steps[end-24:end],strict=True),end-23):
                assert x['rows']==y['rows'] and x['step']==y['step']==j and x['before']==before
                before=x['after'];vals=x['alpha'];assert max(abs(v-vals[0][0]) for row in vals[:2] for v in row)<1e-6
                if arm=='constant':assert abs(vals[2][0]-vals[0][0])<1e-6
                if j==1:assert vals==[[.5,.5]]*3
                alpha[str(x['rows'][0][1][2])].append(vals[0][0]);grads.append(x['norm']);losses.append(x['loss'])
                pred=[row[1] for row in x['scores']];tally+=best(pred[0])==best(pred[1]);total=0
                for i,((s,q,a,b),z) in enumerate(zip(x['rows'],pred,strict=True)):
                    probs=[math.exp(v-max(z)) for v in z];den=sum(probs);truth=probs[b] if i!=1 else den-probs[a]
                    total-=math.log(truth/den)/3
                detail=x['detail'];errs.extend((abs(total-detail['task']),abs(total+.1*detail['source']+.15*sum(detail['reconstruct'])-x['loss'])))
            stages.append(dict(end=end,loss=sum(losses)/24,grad=sum(grads)/24,same=tally,alpha=alpha))
        train[arm]=dict(stages=stages,gate=before)
    assert max(errs)<1e-4
    return dict(shared=shared,after=16,offlineDamage=0,arms=train),seen,d,max(errs)


def table(root,seed,mode,c,training):
    data=load((PREV if mode=='exclude' else root)/f'{seed}-{mode}-c{c}/trace.json.gz');assert data['shared']==training['shared']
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


def structure(root,seed,m,c,seen,meta):
    doc=load(root/f'{seed}-{m}-c{c}/trace.json.gz');ref=load(PREV/f'{seed}-exclude-c{c}/trace.json.gz')
    expected=hashlib.sha256(b'w'+bytes(512)).hexdigest() if m=='half' else meta['arms']['constant' if m=='constant' else 'cue']['gate']
    assert doc['gate']==expected
    vectors={};alphas=[]
    for b,old in zip(doc['batches'],ref['batches'],strict=True):
        for r,a in zip(b['rows'],old['rows'],strict=True):
            assert all(a[k]==r[k] for k in ('receipt','question','queries','initial'))
            assert max(gap(r[k],a[k]) for k in ('prediction','frozen'))<=1e-4
            assert list(map(best,r['frozen']))==list(map(best,a['frozen']))
            alphas.append(r['alpha']);s=tuple(r['question'])
            for layer,u in r['vectors'].items():
                for key,v in [(s,u['write']),*zip(map(tuple,r['queries'][:3]),u['read'],strict=True)]:
                    prev=vectors.setdefault((layer,key),v);assert len(v)==64 and gap(prev,v)<=1e-5
    assert len(vectors)==32 and max(alphas)-min(alphas)<1e-6
    layers={}
    for l in ('2','4'):
        rows=[]
        for q in sorted(q for layer,q in vectors if l==layer and q not in seen):
            a,b,_=q;positive,negative=(a,b^2,c),(a^2,b,c)
            if c==35:positive,negative=negative,positive
            def cos(s):
                def unit(t):
                    x=vectors[l,t];length=math.sqrt(sum(v*v for v in x));assert 1.599<length<1.601
                    return [v/length for v in x]
                return 1-math.dist(unit(q),unit(s))**2/2
            x,y=cos(positive),cos(negative);rows.append(dict(query=list(q),related=x,other=y,delta=x-y))
        assert len(rows)==12
        layers[l]=dict(rows=rows,positive=sum(r['delta']>0 for r in rows),mean=sum(r['delta'] for r in rows)/12)
    return dict(alpha=sum(alphas)/64,gate=expected,layers=layers)


def equal(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k,v in a.items():equal(v,b[k])
    elif isinstance(a,list):
        for x,y in zip(a,b,strict=True):equal(x,y)
    elif isinstance(a,float):assert abs(a-b)<1e-6,(a,b)
    else:assert a==b,(a,b)


def verify(root,score):
    results={};nums=[];loss=[];structural=[];behavior=[]
    for seed in (282000,283000):
        train,seen,d,e=history(root,seed);nums.append(d);loss.append(e);methods={};wins={}
        for m in MODES:
            source={};cues={}
            for c in (34,35):source[c],cues[str(c)]=table(root,seed,m,c,train)
            for c in (34,35):
                data,win=recount(c,source,seen);wins[m,c]=win;v=cues[str(c)];v.update(data);v['comparisons']={}
                if m!='exclude':v['geometry']=structure(root,seed,m,c,seen,train)
            both=len(wins[m,34]&wins[m,35]);methods[m]=dict(cues=cues,both=both)
            if m!='cue':continue
            for key,v in cues.items():
                c=int(key);a=wins[m,c];h=v['held'];j=len(a)
                for other in MODES[:-1]:
                    b=wins[other,c];v['comparisons'][other]=dict(added=len(a-b),lost=len(b-a),net=len(a)-len(b))
                g=v['geometry'];gate=dict(transfer=j>=24,frozen=j>=5,wrong=h['wrong']<=j-5,
                    mismatch=h['mismatch']<=3*j-15,selective=h['repeat']+15<=h['related'],same=v['trained']['same']+h['same']>=39,
                    both=both>=12,offline=train['offlineDamage']==0,online=v['damage']<=51,
                    controls=all(j>=len(wins[z,c])+5 for z in MODES[:-1]))
                behavior.extend(gate.values());aux={'alpha':g['alpha']>=.6 if c==34 else g['alpha']<=.4}
                for l,p in g['layers'].items():aux['layer'+l]=p['positive']>=9 and p['mean']>=.05
                structural.extend(aux.values());v['gates']=dict(gate,**aux)
                assert abs(g['alpha']+methods['reverse']['cues'][key]['geometry']['alpha']-1)<1e-6
                assert methods['half']['cues'][key]['geometry']['alpha']==.5
        assert abs(methods['constant']['cues']['34']['geometry']['alpha']-methods['constant']['cues']['35']['geometry']['alpha'])<1e-6
        results[str(seed)]=dict(training=train,methods=methods)
    equal(dict(results=results,decision=dict(structure=all(structural),behavior=all(behavior),passed=all(structural+behavior))),json.loads(json.dumps(score,allow_nan=False)))
    return max(nums),max(loss)


def audit(root):
    sources=load(STORE/'sources.json');records=load(STORE/'records.json');assert len(records)==34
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
    print('Verified 384 gate steps, 1280 writes and 20 conditions. Derivative and loss errors:',error,score['decision'])


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path,default=STORE,nargs='?')
    audit(cli.parse_args().root)
