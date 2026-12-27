"""Factorial paired interventions after the sixth blind prediction. No seventh event."""
from pathlib import Path
import gzip, json, hashlib, runpy
HERE=Path(__file__).resolve().parent
PREV=runpy.run_path(str(HERE.parent/'novel_1245/probe.py'))
Reader,guard,cli,net,np,rank,stamp,reset,fingerprint,SITES,remove,inspect=(PREV[k] for k in
    ('Reader','guard','cli','net','np','rank','stamp','reset','fingerprint','SITES','remove','inspect'))


def check():
    guard()
    if any((p/'STOP').exists() for p in (HERE,HERE/'results',HERE/'evidence')):raise SystemExit('STOP')


def transfer(model,x,y,state):
    mark=fingerprint(state)
    out=model.teach(x,y,state,True)
    off=model.teach(x,y,state,False);alt=model.teach(x,y%4+1,state,False)
    assert mark==fingerprint(state)==fingerprint(off['state'])==fingerprint(alt['state'])
    assert np.array_equal(out['scores'],off['scores']) and np.array_equal(out['scores'],alt['scores'])
    reset(off['state'],alt['state'])
    return out


def batch(model,questions,refs):
    state=net.start(model.p,8); rows=[dict(arms={}) for _ in refs]
    assert all(stamp(state,i)==r['initial'] for i,r in enumerate(refs))
    try:
        for step in range(6):
            check(); events=[r['steps'][step] for r in refs]
            x=np.array([[questions[2+e['item']]] for e in events]); before=fingerprint(state)
            raw,keys=model.read(x,state);blind=rank(raw)
            assert all(blind[i,0].tolist()==e['pre'] for i,e in enumerate(events))
            if step==5:break
            y=np.array([[e['receipt']+1] for e in events]); z=transfer(model,x,y,state)
            reset(state);state=z['state']
            for i,e in enumerate(events):
                assert e['native']==z['scores'][i,0].tolist() and e['updated']==stamp(state,i)
        for project in (False,True):
            origin={k:v.copy() for k,v in state.items()}
            if project:
                stats=remove(model,x,origin,keys)
                for r,s in zip(rows,stats):r['projection']=s
            cleared={k:v.copy() for k,v in origin.items()}
            for k in SITES:cleared[k+'U2'].fill(0)
            check(); y=np.array([[e['receipt']+1] for e in events])
            full=transfer(model,x,y,origin); cut=transfer(model,x,y,cleared)
            try:
                assert np.array_equal(full['scores'],cut['scores']) and net.MU==.35
                gap=0.
                for site in SITES:
                    for name in ('F1','U1'):
                        k=site+name; assert np.array_equal(full['state'][k],cut['state'][k])
                    k=site+'U2'; diff=full['state'][k].astype(float)-cut['state'][k]
                    gap=max(gap,float(np.max(abs(diff-.35*origin[k].astype(float)))))
                assert gap<=1e-6
                for tag,start,z in [('project' if project else 'original',origin,full),
                                    ('both' if project else 'clear',cleared,cut)]:
                    reads=inspect(model,z['state'],questions)
                    for i,r in enumerate(rows):
                        if tag=='original':
                            assert reads[i]==refs[i]['before'] and z['scores'][i,0].tolist()==events[i]['native']
                        r['arms'][tag]=dict(start=stamp(start,i),native=z['scores'][i,0].tolist(),
                                            gap=gap,read=reads[i])
            finally:reset(origin,cleared,full['state'],cut['state'])
        assert fingerprint(state)==before
        return rows
    finally:reset(state)


def run(dest,base,gate,seed,arm,trained,cue):
    check(); m=Reader(base,gate,seed,arm,trained); out={}; key=f'{seed}-c{cue}.json.gz'
    for name,folder in [('A','amend_1242'),('B','novel_1245')]:
        src=HERE.parent/folder/'results';raw=(src/key).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==json.loads((src/'records.json').read_bytes())[key]
        doc=json.loads(gzip.decompress(raw));assert doc['identity']==m.meta and doc['extra']==m.extra
        assert m.projection==doc['projection'] and doc['seed']==seed and doc['first']==cue
        out[name]=[]
        for i in (0,8,16):
            out[name].extend(batch(m,doc['questions'],doc['rows'][i:i+8]))
    m.check();check();dest.mkdir(exist_ok=True)
    with (dest/key).open('xb') as f:f.write(gzip.compress(json.dumps(out,sort_keys=True).encode(),mtime=0))
    print('Verified 48 six-step episodes and four paired outcomes',seed,cue,flush=True)


if __name__=='__main__':
    p=cli(); p.add_argument('cue',type=int,choices=(34,35));run(**vars(p.parse_args()))
