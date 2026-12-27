"""T1238: read-only extrapolation at a fixed state. T1236 runs the original writes."""
from pathlib import Path
import sys,json,gzip,hashlib
from time import perf_counter_ns as clock
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'separation_1236'))
from separation import Probe,net,batch,prior,np,SITES,fingerprint,cli,SRC,stop as previous


def stop():
    previous()
    if any((d/'STOP').exists() for d in (HERE,HERE/'results',HERE/'evidence')):
        raise SystemExit('STOP')


class Carry(Probe):
    gap=0.
    overhead=0

    def evidence(self,x,state):
        stop();before=fingerprint(state)
        actual=super().evidence(x,state)
        assert (net.RATE,net.MU)==(.15,.35)
        start=clock();view=dict(state)
        try:
            for site in SITES:
                f=site+'F2';u=state[site+'U2'].astype(float)
                view[f]=state[f].astype(float)-net.RATE*net.MU/(1-net.MU)*u
                assert not np.shares_memory(view[f],state[f])
                if self.check_span:
                    step=state[f].astype(float)
                    for _ in range(32):
                        u*=net.MU;step-=net.RATE*u
                    self.gap=max(self.gap,float(abs(step-view[f]).max()))
                    assert self.gap<=1e-10
            estimate=super().evidence(x,view)
            self.overhead+=clock()-start
            assert before==fingerprint(state)
            return dict(base=actual['base'],metric=actual['metric'],tail=estimate['base'],tailMetric=estimate['metric'])
        finally:
            for key,z in view.items():
                if z is not state[key]:z.fill(0)
            assert before==fingerprint(state)


def run(dest,base,gate,seed,arm,trained,cue,part):
    stop();assert arm=='cue'
    key=f'{seed}-c{cue}-p{part+1}/trace.json.gz';raw=(SRC/key).read_bytes()
    sha=hashlib.sha256(raw).hexdigest();assert sha==json.loads((SRC/'records.json').read_bytes())[key]
    d=json.loads(gzip.decompress(raw));assert (d['seed'],d['cue'],d['part'])==(seed,cue,part)
    m=Carry(base,gate,seed,arm,trained);m.check_span=part==-1
    assert d['identity']==m.meta and d['extra']==m.extra and d['projection']==m.projection
    batches=[];times=[];cost=0
    for src in d['batches']:
        data,t,ns=batch(m,src,d,part==-1);data['seriesGap']=m.gap;batches.append(data);times.append(t);cost+=ns
    stop();m.check();assert m.signature==fingerprint(m.dual);dest.mkdir()
    prior.dump(dest/'trace.json.gz',dict(source=sha,dual=m.signature,bytes=sum(v.nbytes for v in m.dual.values()),
              identity=m.meta,batches=batches,keygap=m.keygap))
    prior.dump(dest/'time.json',dict(setup38=m.setup,ns38=cost,overhead=m.overhead,batches=times,fit=m.fit_ns,projection=m.ns,span=m.span_ns))
    print('completed',seed,cue,part,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=cli();p.add_argument('cue',type=int,choices=(34,35));p.add_argument('part',type=int,choices=(-1,0,8,16))
    run(**vars(p.parse_args()))
