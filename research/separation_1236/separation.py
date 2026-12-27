"""Fixed T1234 writes. Measure cue-specific energy in four coordinate systems."""
from pathlib import Path
import sys,gzip,json,hashlib
from time import perf_counter_ns as clock
HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'mixed_1234/results'
sys.path.insert(0,str(HERE.parent/'residual_1232'))
from residual import Reader,net,unit,np,SITES,OPTIONS,blind,guard,prior,fingerprint,cli
from span import stamp,reset,snapshot


def stop():
    guard()
    if any((p/'STOP').exists() for p in (HERE,HERE/'results',SRC,SRC.parent)):
        raise SystemExit('STOP')


class Probe(Reader):
    def __init__(self,*args):
        super().__init__(*args)
        start=clock();x=np.array(self.fit['inputs'])[:,None,:]
        keys=self.precise_keys(x,self.forward(blind(x),None)['keys']);self.dual={}
        for k in SITES:
            h=unit(net.gelu(net.Tensor(keys[k][:,0])@self.p[k+'F1'].astype(float)).v)
            self.dual[k]=h@self.maps32[k]
            assert np.max(abs(self.dual[k]@h.T-np.eye(24)))<1e-6
        self.signature=fingerprint(self.dual);self.setup=clock()-start

    def evidence(self,x,state):
        # No pooling across people or across queries. Only the hint embedding selects P.
        coeff=unit(self.p['tokens'][x[:,:,2]])@self.basis.T
        result={k:[] for k in ('base','metric','plain','reverse')}
        for k in SITES:
            d=state[k+'F2'].astype(float)-self.p[k+'F2']
            values=unit(self.p[k+'values'][list(OPTIONS)])
            def energy(z):return np.square(unit(z,(1,2))@values.T).sum(1)
            def parts(a):return self.ops[k+'F2'][None]@a[:,None]
            a=parts(d);b=parts(self.maps32[k]@d);c=energy(self.dual[k]@d)
            block={name:[] for name in result}
            for j in range(x.shape[1]):
                project=lambda v:np.einsum('nd,ndij->nij',coeff[:,j],v)
                cue=project(a)
                block['base'].append(energy(cue))
                block['metric'].append(energy(self.dual[k]@cue))
                block['plain'].append(c)
                block['reverse'].append(energy(project(b)))
            for name,z in block.items():result[name].append(np.stack(z,axis=1))
        out={name:np.mean(z,axis=0) for name,z in result.items()}
        assert all(np.isfinite(v).all() and v.min()>=0 and v.max()<=1+1e-10 for v in out.values())
        return out


def batch(m,src,d,check):
    state=net.start(m.p,8);rows=src['rows'];enabled=src['enabled'];times=[]
    marks=[[stamp(state,i)] for i in range(8)]
    assert [r['initial'] for r in rows]==[v[0] for v in marks]
    try:
        for n,k in enumerate(src['order']):
            stop();before=fingerprint(state);x=np.tile(np.array(d['items'][k]),(8,1,1))
            start=clock();pred=m.forward(blind(x),state);t1=clock()
            assert fingerprint(pred['state'])==before
            # Access only this receipt after the prediction, without passing any trace to the reader.
            ys=np.array([[row['steps'][n]['receipt']+1] for row in rows])
            start2=clock();out=m.teach(x,ys,state,enabled);t2=clock()
            assert np.array_equal(pred['scores'][:,0],np.array([r['steps'][n]['raw'] for r in rows]))
            if not check:
                control=m.teach(x,ys%4+1,state,False)
                assert np.array_equal(control['scores'],out['scores']) and fingerprint(control['state'])==before
                reset(control['state'])
            assert np.array_equal(out['scores'][:,0],np.array([r['steps'][n]['source'] for r in rows]))
            if check:
                alt=m.teach(x,ys%4+1,state,enabled)
                assert np.array_equal(alt['scores'],out['scores'])
                assert (fingerprint(alt['state'])==fingerprint(out['state']))==(not enabled)
                reset(alt['state'])
            assert fingerprint(state)==before
            reset(state);state=out['state']
            for i,row in enumerate(rows):
                a=row['steps'][n];marks[i].append(stamp(state,i))
                assert a['item']==k and marks[i][-1]==a['updated']
                if not enabled:assert marks[i][-1]==marks[i][0]
            times.append([t1-start,t2-start2,0])
        q=np.tile(np.array(d['tests']),(8,1,1));before=fingerprint(state)
        start=clock();r,_=m.read(q,state);snap=snapshot(r);start2=clock();ev=m.evidence(q,state);end=clock()
        times[-1][-1]=end-start
        base=float(np.max(abs(ev['base']-r['value'])));reverse=0.
        assert base<=1e-6
        if check:
            mirror=m.evidence(q[:,::-1].copy(),state)
            reverse=max(float(np.max(abs(z-mirror[name][:,::-1]))) for name,z in ev.items())
            assert reverse<=1e-6
            if not enabled:assert all(not z.any() for z in ev.values())
        records=[]
        for i,row in enumerate(rows):
            assert all(z[i].tolist()==row['steps'][-1][name] for name,z in snap.items())
            assert all(z[i].tolist()==row['scores32'][name] for name,z in m.last.items())
            records.append(dict(states=marks[i],values={name:z[i].tolist() for name,z in ev.items()}))
        m.last=None;assert fingerprint(state)==before
        return dict(mode=src['mode'],baseGap=base,reverseGap=reverse,rows=records),times,end-start2
    finally:reset(state)


def run(dest,base,gate,seed,arm,trained,cue,part):
    stop();assert arm=='cue'
    key=f'{seed}-c{cue}-p{part+1}/trace.json.gz';raw=(SRC/key).read_bytes()
    sha=hashlib.sha256(raw).hexdigest();assert sha==json.loads((SRC/'records.json').read_bytes())[key]
    d=json.loads(gzip.decompress(raw));assert (d['seed'],d['cue'],d['part'])==(seed,cue,part)
    m=Probe(base,gate,seed,arm,trained);m.check_span=part==-1
    assert d['identity']==m.meta and d['extra']==m.extra and d['projection']==m.projection
    batches=[];times=[];cost=0
    for src in d['batches']:
        data,t,ns=batch(m,src,d,part==-1);batches.append(data);times.append(t);cost+=ns
    stop();m.check();assert m.signature==fingerprint(m.dual);dest.mkdir()
    prior.dump(dest/'trace.json.gz',dict(source=sha,dual=m.signature,bytes=sum(v.nbytes for v in m.dual.values()),
              identity=m.meta,batches=batches,keygap=m.keygap))
    prior.dump(dest/'time.json',dict(setup36=m.setup,ns36=cost,batches=times,fit=m.fit_ns,projection=m.ns,span=m.span_ns))
    print('completed',seed,cue,part,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=cli();p.add_argument('cue',type=int,choices=(34,35));p.add_argument('part',type=int,choices=(-1,0,8,16))
    run(**vars(p.parse_args()))
