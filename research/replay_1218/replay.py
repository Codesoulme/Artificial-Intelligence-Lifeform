"""Probe actual training support-query combinations at the frozen endpoint."""
import argparse,sys,json,gzip,hashlib
from pathlib import Path
from time import perf_counter_ns as clock
import numpy as np
HERE=Path(__file__).resolve().parent
CTX=HERE.parent/'context_1217'
sys.path.insert(0,str(CTX))
from context_key import (net,prior,restore,archive,run,fingerprint,blind,stop,TRAINED,
                         SEEDS,learn,OPTIONS,unchanged,lesson,schedule)


def guard():
    stop()
    if any((d/'STOP').exists() for d in (HERE,HERE/'results',HERE/'evidence',CTX,CTX/'results')):
        raise SystemExit('STOP')


def history(seed,arm,cue):
    root=CTX/'results';key=f'{seed}-{arm}-c{cue}/trace.json.gz'
    buf=(root/key).read_bytes()
    assert hashlib.sha256(buf).hexdigest()==json.loads((root/'records.json').read_bytes())[key]
    doc=json.loads(gzip.decompress(buf))
    rows={(tuple(x['question']),x['receipt']):x for b in doc['batches'] for x in b['rows']}
    assert len(rows)==64
    return doc,rows


def examples(seed,arm,cue):
    steps=schedule(seed);logged=[v['rows'] for n in (24,48,72,96) for v in archive(f'{seed}-{arm}-s{n}/train.json')['records']]
    assert json.loads(json.dumps(steps))==logged
    study={};count=0;sample=None
    for i,b in enumerate(steps):
        if b[0][1][2]!=cue:continue
        count+=1
        if sample is None:sample=(i,b)
        for s,q,y,_ in b[:2]:study.setdefault((s,y),set()).add(q)
    assert len(study)==16 and count==48 and all(len(v)==2 for v in study.values())
    return sorted((s,y,sorted(v)) for (s,y),v in study.items()),sample


def execute(dest,base,gate,seed,arm,trained,cue):
    guard();p,w,proj,meta=restore(base,gate,seed,arm,trained)
    doc,ref=history(seed,arm,cue)
    assert all(doc[k]==v for k,v in meta.items())
    samples,(step,raw)=examples(seed,arm,cue)
    results=[];gaps=[];timer=[];batchcheck={};first=lesson(raw)
    for idx in (0,8):
        guard();starttime=clock();items=samples[idx:idx+8]
        q=np.array([[s] for s,_,_ in items]);labels=np.array([[y+1] for _,y,_ in items])
        queries=np.array([[*ref[s,y]['queries'][:3],*qs] for s,y,qs in items])
        start=net.start(p,8);initial=fingerprint(start)
        def predict(x,state,enabled,dummy=1):
            a,b,c,d,e,f=blind(x)
            out=run(p,w,arm,proj,(a,b,c*dummy,d,e,f),enabled,state=state,mode='off')
            assert fingerprint(out['state'])==fingerprint(state)
            return out['scores']
        def sig(state,i):return fingerprint({k:v[i:i+1] for k,v in state.items()})
        before=predict(queries,start,True);pred=predict(q,start,True)
        gaps.append(learn.match(pred,before[:,:1]))
        data=[]
        for i,(s,y,qs) in enumerate(items):
            r=ref[s,y];assert sig(start,i)==r['initial']
            gaps.extend((learn.match(before[i,:3],np.array(r['frozen'][:3])),learn.match(pred[i,0],np.array(r['prediction']))))
            data.append(dict(source=s,y=y,questions=qs,initial=sig(start,i),before=before[i,3:].tolist()))
        for enabled,name,field,statekey in [(True,'on','after','updated'),(False,'off','disabled','disabledState')]:
            src=np.ones_like(labels)
            state=run(p,w,arm,proj,(q,src,labels,src,1,OPTIONS),enabled,state=start)['state']
            try:
                assert fingerprint(start)==initial
                after=predict(queries,state,enabled)
                assert np.array_equal(after,predict(queries,state,enabled,4))
                for i,(s,y,_) in enumerate(items):
                    row=ref[s,y];mark=sig(state,i);assert mark==row[statekey]
                    gaps.append(learn.match(after[i,:3],np.array(row[field][:3])))
                    data[i][name]=dict(state=mark,scores=after[i,3:].tolist())
            finally:
                for v in state.values():v.fill(0)
        for v in start.values():v.fill(0)
        results.extend(data);timer.append(clock()-starttime)
    for enabled,name in [(True,'on'),(False,'off')]:
        x,src,y,m,n,opts=first;fake=y.copy();fake[:,1]=1
        def check(z):return run(p,w,arm,proj,(x,src,z,m,n,opts),enabled)
        trial=check(fake);fake[:,1]=4;alt=check(fake)
        assert np.array_equal(trial['scores'],alt['scores']) and fingerprint(trial['state'])==fingerprint(alt['state'])
        for j,(s,q,y,_) in enumerate(raw[:2]):
            sample,=[r for r in results if r['source']==s and r['y']==y]
            gaps.append(learn.match(trial['scores'][j,1],np.array(sample[name]['scores'][sample['questions'].index(q)])))
        batchcheck[name]=trial['scores'][:2,1].tolist()
        for state in (trial['state'],alt['state']):
            for v in state.values():v.fill(0)
    guard();unchanged(meta,p,w,proj)
    dest.mkdir(parents=True,exist_ok=False)
    prior.dump(dest/'trace.json.gz',dict(**meta,cue=cue,rows=results,step=step+1,check=batchcheck,gap=max(gaps)))
    prior.dump(dest/'time.json',timer)
    print('endpoint',seed,arm,cue,max(gaps),flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('dest','base','gate'):cli.add_argument(k,type=Path)
    cli.add_argument('seed',type=int,choices=SEEDS);cli.add_argument('arm',choices=TRAINED)
    cli.add_argument('trained',type=Path);cli.add_argument('cue',type=int,choices=(34,35))
    execute(**vars(cli.parse_args()))
