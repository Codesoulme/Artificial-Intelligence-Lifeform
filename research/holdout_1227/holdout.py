"""T1227, derived from T1225 trial.py. The scorer alone supplies possible target completions."""
from pathlib import Path
from time import perf_counter_ns as clock
from itertools import product
import sys,json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'scope_1223'))
from scope import Reader,net,prior,np,reset,fingerprint,cli,stop,learn


def anchor(seed,cue):
    rows=json.loads((HERE.parent/'ambiguity_1224/results/anchors.json').read_bytes())
    pool=[r for r in rows if r['seed']==seed and r['query'][2]==cue]
    q,s=max((r['query'],r['source']) for r in pool)
    ref={r['y']:r for r in pool if r['query']==q and r['source']==s}
    assert len(ref)==4
    axis,=[i for i in range(2) if q[i]!=s[i]]
    order=ref[0]['order']
    items=[]
    for value in order:
        row=q.copy();row[axis]=[16,24][axis]+value;items.append(row)
    assert items[0]==s and items.pop()==q
    return ref,items,[q,*items,[*q[:2],69-cue],*prior.OLD]


def rank(r):
    mass=r['value'].sum(-1,keepdims=True)
    z=np.divide(-4*r['value'],mass,out=np.zeros_like(r['value']),where=mass>0)
    personal=r['energy'].mean(-1)>.125
    soft=(r['scope']>.5)&(mass[:,:,0]>0)
    return np.where(personal[:,:,None],r['after'].astype(float)-r['before'],
                    np.where(soft[:,:,None],z,r['before']))


def stamp(state,i):
    return fingerprint({k:v[i:i+1] for k,v in state.items()})


def episode(m,seed,cue,mode,labels,check=False,probe=None):
    ref,items,tests=anchor(seed,cue)
    seq=dict(normal=[0,1,2],reverse=[0,2,1],same=[0,0,0],disabled=[0,1,2])[mode]
    n=len(labels);assert 1<=n<=8
    state=net.start(m.p,n)
    rows=[dict(labels=list(ys),initial=stamp(state,i),steps=[]) for i,ys in enumerate(labels)]
    times=[];gaps=[]
    try:
        for j,k in enumerate(seq):
            stop()
            if (HERE/'STOP').exists():raise SystemExit('STOP')
            x=np.tile(np.array(items[k]),(n,1,1))
            mark=fingerprint(state)
            start=clock()
            pred,_=m.read(x,state)
            pre=rank(pred)
            t1=clock()
            y=np.array([[ys[k]+1] for ys in labels])
            changed=m.teach(x,y,state,mode!='disabled')
            t2=clock()
            # The native source gate distinguishes queries from receipts.
            # Match scores at identical source status with the label changed and writing off.
            control=m.teach(x,y%4+1,state,False)
            gaps.append(learn.match(control['scores'],changed['scores']))
            assert fingerprint(control['state'])==mark
            reset(control['state'])
            assert fingerprint(state)==mark
            if check:
                swapped=m.teach(x,y%4+1,state,mode!='disabled')
                assert np.array_equal(swapped['scores'],changed['scores'])
                assert (fingerprint(swapped['state'])==fingerprint(changed['state']))==(mode=='disabled')
                reset(swapped['state'])
            reset(state);state=changed['state']
            assert (fingerprint(state)==mark)==(mode=='disabled')
            q=np.tile(np.array(tests if j==2 or (mode=="same" and j==0) else tests[:1]),(n,1,1))
            mark=fingerprint(state)
            t3=clock();r,_=m.read(q,state);z=rank(r);t4=clock()
            assert np.isfinite(z).all()
            if check:
                other,_=m.read(q[:,::-1].copy(),state,4)
                for key,v in r.items():
                    diff=abs(v-other[key][:,::-1]).max()
                    assert diff<=1e-4,(key,diff)
                assert np.array_equal(rank(other)[:,::-1].argmax(-1),z.argmax(-1))
            assert fingerprint(state)==mark
            for i,row in enumerate(rows):
                a=ref[labels[i][0]]
                updated=stamp(state,i)
                if i==0 and probe is not None:
                    if n>1:probe.append({k:v[:1].copy() for k,v in state.items()})
                    else:
                        errors={k:float(abs(v-probe[j][k]).max()) for k,v in state.items()}
                        assert max(errors.values())<=1e-5,errors
                        row.setdefault('matrixGap',[]).append(errors)
                assert row['initial']==a['initial']
                if mode=='disabled':
                    assert updated==row['initial'] and np.array_equal(r['before'],r['after'])
                elif j==0:
                    if n>1:assert updated==a['updated'],(mode,n,i,updated,a['updated'])
                    for key,old in [('native','native'),('forced','off'),('scoped','scoped')]:
                        assert r[key][i,0]==a[old]
                row['steps'].append(dict(item=k,receipt=int(y[i,0])-1,pre=pre[i,0].tolist(),
                         raw=pred['after'][i,0].tolist(),source=changed['scores'][i,0].tolist(),updated=updated,rank=z[i].tolist(),
                         **{key:r[key][i].tolist() for key in ('before','after','energy','scope','value')}))
            times.append([t1-start,t2-t1,t4-t3])
        return rows,times,max(gaps),sum(v.nbytes for v in state.values())//n
    finally:
        reset(state)


def run(dest,base,gate,seed,arm,trained,cue,part):
    assert arm=='cue'
    m=Reader(base,gate,seed,arm,trained)
    ref,items,tests=anchor(seed,cue)
    doc=dict(identity=m.meta,spec=m.spec,seed=seed,cue=cue,items=items,tests=tests,part=part)
    batches=[];timing=[];probe=[]
    if part==-1:
        cases=[(i,(i+1)%4,(i+2)%4) for i in range(4)]
        work=[('disabled',cases*2),('same',cases*2),('normal',cases*2),('normal',cases[:1])]
    else:
        cases=list(product(range(4),repeat=3))[part:part+16]
        work=[(mode,cases[i:i+8]) for mode in ('normal','reverse') for i in (0,8)]
    for mode,ys in work:
        rows,times,gap,size=episode(m,seed,cue,mode,ys,part==-1,probe if mode=='normal' and part==-1 else None)
        batches.append(dict(mode=mode,rows=rows,gap=gap,personalBytes=size))
        timing.append(times)
    if part==-1:
        for a,b in zip(*(d['rows'][0]['steps'] for d in batches[-2:])):
            assert np.array_equal(np.argmax(a['rank'],axis=-1),np.argmax(b['rank'],axis=-1))
            for key in ('rank','after','before','energy','scope','value'):
                assert abs(np.array(a[key])-np.array(b[key])).max()<=1e-4
    reset(*probe)
    m.check();stop();dest.mkdir()
    prior.dump(dest/'trace.json.gz',dict(**doc,batches=batches))
    prior.dump(dest/'time.json',timing)
    print('verified' if part==-1 else 'measured',seed,cue,part,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    parser=cli();parser.add_argument('cue',type=int,choices=(34,35))
    parser.add_argument('part',type=int,choices=(-1,0,16,32,48))
    run(**vars(parser.parse_args()))
