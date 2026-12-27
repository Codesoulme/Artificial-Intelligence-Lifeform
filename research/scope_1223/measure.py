"""One write. No teaching keys, receipt labels or row roles available to read()."""
from time import perf_counter_ns as clock
from scope import Reader,cli,net,prior,np,reset,fingerprint,stop,learn,PREV
from energy import json,gzip,hashlib


def batch(m,cue,first,ref):
    x=np.array([[(16+i//4,24+i%4,cue)] for i in (first,first+1) for _ in range(4)])
    y=(np.arange(8)%4+1)[:,None]
    tests=np.array([[s,(a^2,b,c),(a,b^2,c),*prior.OLD,(a,b,69-c),(a^1,b,c),(a,b^1,c)]
                    for s in x[:,0] for a,b,c in [s]])
    s=net.start(m.p,8);initial=fingerprint(s)
    active=off=single=written={}
    try:
        start=clock();pred,_=m.read(x,s);t1=clock()
        active=m.teach(x,y,s)['state'];t2=clock()
        assert not pred['energy'].any() and (pred['mask']==-1).all()
        mark=fingerprint(active);assert mark!=initial==fingerprint(s)
        r,_=m.read(tests,active);t3=clock()
        gaps=[learn.match(pred['before'],r['before'][:,:1])]
        off=m.teach(x,y,s,False)['state'];assert fingerprint(off)==initial
        j=(first//2+cue)%8;sl=slice(j,j+1)
        single=net.start(m.p,1)
        written=m.teach(x[sl],y[sl],single)['state']
        alone,_=m.read(tests[sl],written)
        alternate,_=m.read(tests[sl,::-1].copy(),written,4)
        disabled,_=m.read(tests[sl],{k:v[sl] for k,v in off.items()})
        assert (disabled['mask']==-1).all() and not disabled['energy'].any() and np.array_equal(disabled['before'],disabled['after'])
        gaps.append(learn.match(disabled['before'],r['before'][sl]))
        for k,v in alone.items():
            for other in (r[k][sl],alternate[k][:,::-1]):
                if k in ('before','after'):gaps.append(learn.match(v,other))
                elif k in ('energy','scope','value'):
                    err=float(abs(v-other).max());assert err<=1e-5;gaps.append(err)
                else:assert np.array_equal(v,other),k
        assert fingerprint(active)==mark and fingerprint(s)==initial
        out=[]
        for i in range(8):
            orig=ref[4*first+i]
            def sig(d):return fingerprint({k:v[i:i+1] for k,v in d.items()})
            assert orig['initial']==sig(s)==sig(off) and orig['updated']==sig(active)
            assert orig['question']==x[i,0].tolist() and orig['receipt']==y[i,0]-1
            assert orig['queries']==tests[i].tolist()
            gaps.append(learn.match(pred['before'][i,0],np.array(orig['first'])))
            for k,a in [('before','before'),('after','after')]:
                gaps.append(learn.match(r[k][i],np.array(orig[a])))
            for k in ('forced','selective','frozen','empty','native','ungated','gatedNative'):
                assert orig[k]==r[k][i].tolist()
            assert abs(np.asarray(orig['energy'])-r['energy'][i]).max()<=1e-5
            out.append(dict(question=x[i,0].tolist(),receipt=int(y[i,0])-1,
                            initial=sig(s),updated=sig(active),queries=tests[i].tolist(),
                            first=pred['before'][i,0].tolist(),**{k:v[i].tolist() for k,v in r.items()}))
        return dict(start=first,checked=j,diff=max(gaps),rows=out,bytes=sum(v.nbytes for v in s.values())//8),[t1-start,t2-t1,t3-t2]
    finally:reset(s,active,off,single,written)


def measure(dest,base,gate,seed,arm,trained,cue,first):
    m=Reader(base,gate,seed,arm,trained)
    path=PREV/'results';key=f'{seed}-{arm}-c{cue}/trace.json.gz'
    raw=(path/key).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==json.loads((path/'records.json').read_bytes())[key]
    record=json.loads(gzip.decompress(raw))
    assert record['identity']==m.meta and record['fit']==m.fit
    ref=[r for b in record['batches'] for r in b['rows']]
    assert len(ref)==64
    data=[];times=[]
    for i in (first,first+2):
        v,t=batch(m,cue,i,ref);data.append(v);times.append(t)
    m.check();stop();dest.mkdir()
    prior.dump(dest/'trace.json.gz',dict(identity=m.meta,spec=m.spec,cue=cue,fit=m.fit,batches=data))
    prior.dump(dest/'time.json',times)
    print('measured',seed,arm,cue,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    parser=cli();parser.add_argument('cue',type=int,choices=(34,35))
    parser.add_argument('first',type=int,choices=(0,4,8,12))
    measure(**vars(parser.parse_args()))
