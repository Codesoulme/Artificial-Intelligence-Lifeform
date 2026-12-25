"""Post-hoc paired removal of flags at the first anomalous receipt. No refitting."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import run1176 as run


def compare(w,event,estimate):
    arm,seed,q,h,details,states = event
    cut = w['cut']
    t0 = cut+3
    k = [[int(len(set(v))!=1) for v in row] for row in w['votes']]
    affected = k[cut][q[cut]]
    origin = states[t0]
    # Hold the raw six-symbol history and both commitments fixed at intervention time.
    changed = origin.copy()
    changed[2+affected] = 0
    paths = []
    for erase in (False,True):
        x = tuple(changed if erase else origin)
        path = []
        for t in range(t0+1,t0+8):
            j = t-3
            c = k[j][q[j]]
            x,_ = run.update(x,2*c+h[j],6,'joint',estimate)
            if not erase:
                assert list(x)==states[t]
            errors = []
            for a,v in enumerate(w['votes'][t]):
                y = w['keep'][t][a]^int(arm=='both')
                output = int(sum(v)>=2)^int(x[k[t][a]]==0)
                errors.append(int(output!=y))
            path.append([list(x[:4]),errors])
        paths.append(path)
    delta = []
    for normal,removed in zip(*paths):
        delta.append([sum(a!=b for a,b in zip(normal[1],removed[1])),sum(removed[1])-sum(normal[1])])
    example = dict(seed=seed,cut=cut,first=affected,second=k[cut+1][q[cut+1]],before=states[t0-1][:4],
                   after=origin[:4],next=paths[0][0],next_erased=paths[1][0],delta=delta)
    return origin[2+affected],delta,example


def main(dest):
    r = json.loads((dest/'report.json').read_bytes())
    estimate = run.reader(r['fit'])
    samples = {}
    with gzip.open(dest/'events.jsonl.gz','rt') as f:
        ws = [json.loads(next(f)) for _ in r['seeds']]
        for line in f:
            event = json.loads(line)
            samples[event[0],event[1]] = event
    example = None
    totals = {}
    for w in ws:
        run.guard()
        seed = w['seed']
        local = {}
        for arm in ('noise','double','both'):
            record = samples[arm,seed]
            flag,delta,detail = compare(w,record,estimate)
            local[arm] = detail
            for label in ['all','same' if detail['first']==detail['second'] else 'different']:
                g = totals.setdefault(arm+'/'+label,[0]*9)
                change,net = map(sum,zip(*delta))
                row = [1,flag,int(change>0),change,net,delta[0][0],delta[0][1],int(net>0),int(net<0)]
                for j,v in enumerate(row):
                    g[j] += v
        double,both = local['double'],local['both']
        assert local['noise']['after']==double['after']==both['after']
        for key in ('next','next_erased'):
            assert double[key][0]==both[key][0]
            assert sum(double[key][1])+sum(both[key][1])==4
        assert double['delta'][0][1]==-both['delta'][0][1]
        if example is None and both['delta'][0][1]>0 and both['first']!=both['second']:
            example = local
    result = dict(totals=totals,example=example,source=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest())
    run.env.env.write(dest/'removal.json',result)
    print('removal',totals)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    main(Path(sys.argv[1]))
