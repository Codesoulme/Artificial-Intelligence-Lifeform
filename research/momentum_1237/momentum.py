"""T1237: Two descendants of the exact same state at step five."""
import gzip,json,sys,hashlib
from pathlib import Path
from time import perf_counter_ns as clock
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'separation_1236'))
from separation import Probe,net,np,blind,SITES,prior,fingerprint,cli,stamp,reset,snapshot,SRC,stop as earlier


def stop():
    earlier()
    if any((d/'STOP').exists() for d in (HERE,HERE/'results',HERE/'evidence')):raise SystemExit('STOP')


def batch(m,src,d,check):
    state=net.start(m.p,8);rows=src['rows'];enabled=src['enabled'];times=[]
    marks=[[stamp(state,i)] for i in range(8)]
    assert [r['initial'] for r in rows]==[v[0] for v in marks] and net.MU==.35
    fork={};after={};extra=0;gap=0.
    try:
        for n,k in enumerate(src['order']):
            stop();before=fingerprint(state);x=np.tile(np.array(d['items'][k]),(8,1,1))
            start=clock();pred=m.forward(blind(x),state);t1=clock()
            assert fingerprint(pred['state'])==before
            assert np.array_equal(pred['scores'][:,0],np.array([r['steps'][n]['raw'] for r in rows]))
            if n==5:
                t0=clock();fork={key:v.copy() for key,v in state.items()}
                for site in SITES:fork[site+'U2'].fill(0)
                forked=[stamp(fork,i) for i in range(8)]
                p=m.forward(blind(x),fork)
                assert np.array_equal(p['scores'],pred['scores']) and fingerprint(p['state'])==fingerprint(fork)
                assert all((forked[i]!=marks[i][-1])==enabled for i in range(8))
                extra=clock()-t0
            ys=np.array([[row['steps'][n]['receipt']+1] for row in rows])
            start2=clock();out=m.teach(x,ys,state,enabled);t2=clock()
            assert np.array_equal(out['scores'][:,0],np.array([r['steps'][n]['source'] for r in rows]))
            if n==5:
                t0=clock();alt=m.teach(x,ys,fork,enabled);extra+=clock()-t0;after=alt['state']
                assert np.array_equal(alt['scores'],out['scores'])
                assert forked==[stamp(fork,i) for i in range(8)]
                for site in SITES:
                    for key in ('F1','U1'):assert np.array_equal(out['state'][site+key],after[site+key])
                    key=site+'U2';diff=out['state'][key].astype(float)-after[key]
                    gap=max(gap,float(abs(diff-net.MU*state[key].astype(float)).max()))
                    assert gap<=1e-6
                    assert np.all(np.any(out['state'][site+'F2']!=after[site+'F2'],axis=(1,2))==enabled)
            if check:
                for st,actual in [(state,out)]+([(fork,alt)] if n==5 else []):
                    other=m.teach(x,ys%4+1,st,enabled)
                    assert np.array_equal(other['scores'],actual['scores'])
                    assert (fingerprint(other['state'])==fingerprint(actual['state']))==(not enabled)
                    reset(other['state'])
            assert fingerprint(state)==before
            reset(state);state=out['state']
            for i,row in enumerate(rows):
                a=row['steps'][n];marks[i].append(stamp(state,i))
                assert a['item']==k and marks[i][-1]==a['updated']
                if not enabled:assert marks[i][-1]==marks[i][0]
            times.append([t1-start,t2-start2,0])
        q=np.tile(np.array(d['tests']),(8,1,1));base=reverse=0.;probe=0
        records=[dict(states=marks[i],fork=forked[i],final=stamp(after,i),values={}) for i in range(8)]
        for st,keys in [(state,('base','metric')),(after,('clear','clearMetric'))]:
            stop();before=fingerprint(st)
            start=clock();r,_=m.read(q,st);snap=snapshot(r);start2=clock();ev=m.evidence(q,st);end=clock()
            times[-1][-1]+=end-start;probe+=end-start2
            base=max(base,float(np.max(abs(ev['base']-r['value']))));assert base<=1e-6
            if check:
                mirror=m.evidence(q[:,::-1].copy(),st)
                reverse=max(reverse,max(float(np.max(abs(z-mirror[name][:,::-1]))) for name,z in ev.items()))
                assert reverse<=1e-6
                if not enabled:assert all(not z.any() for z in ev.values())
            for i,row in enumerate(rows):
                if st is state:
                    assert all(z[i].tolist()==row['steps'][-1][name] for name,z in snap.items())
                    assert all(z[i].tolist()==row['scores32'][name] for name,z in m.last.items())
                else:
                    for name in ('before','energy','coverage','fraction','scope'):
                        assert snap[name][i].tolist()==row['steps'][-1][name]
                    records[i]['personal']=m.last['whiten'][i].tolist()
                    assert (records[i]['final']!=marks[i][-1])==enabled
                for tag,name in zip(keys,('base','metric')):records[i]['values'][tag]=ev[name][i].tolist()
            m.last=None;assert fingerprint(st)==before
        return dict(mode=src['mode'],baseGap=base,reverseGap=reverse,momentumGap=gap,rows=records),times,probe,extra
    finally:reset(state,fork,after)


def run(dest,base,gate,seed,arm,trained,cue,part):
    stop();assert arm=='cue'
    key=f'{seed}-c{cue}-p{part+1}/trace.json.gz';raw=(SRC/key).read_bytes()
    sha=hashlib.sha256(raw).hexdigest();assert sha==json.loads((SRC/'records.json').read_bytes())[key]
    d=json.loads(gzip.decompress(raw));assert (d['seed'],d['cue'],d['part'])==(seed,cue,part)
    m=Probe(base,gate,seed,arm,trained);m.check_span=part==-1
    assert d['identity']==m.meta and d['extra']==m.extra and d['projection']==m.projection
    batches=[];times=[];cost=extra=0
    for src in d['batches']:
        data,t,ns,add=batch(m,src,d,part==-1);batches.append(data);times.append(t);cost+=ns;extra+=add
    stop();m.check();assert m.signature==fingerprint(m.dual);dest.mkdir()
    prior.dump(dest/'trace.json.gz',dict(source=sha,dual=m.signature,bytes=sum(v.nbytes for v in m.dual.values()),
              identity=m.meta,batches=batches,keygap=m.keygap))
    prior.dump(dest/'time.json',dict(setup37=m.setup,ns37=cost,forkCost=extra,batches=times,fit=m.fit_ns,projection=m.ns,span=m.span_ns))
    print('completed',seed,cue,part,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=cli();p.add_argument('cue',type=int,choices=(34,35));p.add_argument('part',type=int,choices=(-1,0,8,16))
    run(**vars(p.parse_args()))
