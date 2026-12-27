"""Supplement T1234 prefix features without changing the original stream or weights."""
from pathlib import Path
import gzip, json, sys, hashlib
from time import perf_counter_ns
HERE = Path(__file__).resolve().parent
SRC = HERE.parent/'mixed_1234/results'
sys.path.insert(0,str(HERE.parent/'span_1230'))
from span import Reader, guard, cli, net, stamp, rank, reset, np, fingerprint


def run(dest,base,gate,seed,arm,trained,cue):
    guard(); start = perf_counter_ns()
    model = Reader(base,gate,seed,arm,trained)
    records = json.loads((SRC/'records.json').read_bytes()); output = {}
    for part in (1,9,17):
        key = f'{seed}-c{cue}-p{part}/trace.json.gz'; buf = (SRC/key).read_bytes()
        assert hashlib.sha256(buf).hexdigest() == records[key]
        doc = json.loads(gzip.decompress(buf)); tests = doc['tests']
        assert model.projection==doc['projection'] and model.meta==doc['identity']
        state = net.start(model.p,8)
        try:
            for i in range(5):
                guard()
                if (HERE/'STOP').exists(): raise SystemExit('STOP')
                k = 3*((cue+i)%2)+i//2
                x = np.tile(np.array(doc['items'][k]),(8,1,1))
                mark = fingerprint(state); pred,_ = model.read(x,state); blind = rank(pred)
                for batch in doc['batches']:
                    if batch['mode']!='UU' and (i!=4 or batch['mode'][cue-34]!='D'):continue
                    refs = [r['steps'][i] for r in batch['rows']]
                    for n,r in enumerate(refs):
                        assert r['item']==k and r['pre']==blind[n,0].tolist()
                    y = np.array([[r['receipt']+1] for r in refs]); after = model.teach(x,y,state,True)['state']
                    try:
                        assert fingerprint(state)==mark
                        for n,r in enumerate(refs): assert stamp(after,n)==r['updated']
                        # Probe only the six other public inputs. Do not pass their labels.
                        q = np.tile(np.array(tests[2:8]),(8,1,1)); tag = fingerprint(after)
                        a,_ = model.read(q,after); b,_ = model.read(q[:,::-1].copy(),after,4)
                        assert tag==fingerprint(after)
                        for f in ('coverage','fraction'):
                            assert np.max(np.abs(a[f]-b[f][:,::-1]))<1e-6
                        for n,r in enumerate(refs):
                            name = f"{part-1+n:02}-{batch['mode']}-{i+1}"
                            output[name] = dict(state=r['updated'],coverage=a['coverage'][n].tolist(),
                                                fraction=a['fraction'][n].tolist())
                        if i<4:
                            reset(state); state=after; after=None
                    finally:
                        if after is not None: reset(after)
        finally: reset(state)
    model.check(); assert len(output)==144
    dest.mkdir(exist_ok=True)
    with (dest/f'{seed}-c{cue}.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(output,sort_keys=True).encode(),mtime=0))
    print('Verified',len(output),'prefix states',seed,cue,(perf_counter_ns()-start)/1e9,flush=True)


if __name__=='__main__':
    p=cli();p.add_argument('cue',type=int,choices=(34,35));run(**vars(p.parse_args()))
