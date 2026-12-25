"""Live split-process demonstration. Only the parent simulates and scores the world."""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path
import run1189 as r
from individual import Backbone, Reader, public_seed, course, world


def send(stream,value):
    stream.write(r.encode(value)+b'\n')
    stream.flush()


def receive(stream):
    item=stream.readline()
    if not item:
        raise EOFError('demonstration pipe closed early')
    return json.loads(item)


def worker(phase,out):
    incoming=sys.stdin.buffer
    outgoing=sys.stdout.buffer
    init=receive(incoming)
    weights=init['weights']
    assert set(weights)==set(r.DEPLOY)
    sig=r.digest([weights[m]['weights'] for m in r.DEPLOY])
    seed=init['seed']
    b=Backbone(public_seed(seed))
    keys=init['keys']
    if phase=='first':
        reader=Reader('bitmap',seed,b)
        h=r.initial()
        pending,outstanding,req=[],[],None
    else:
        checkpoint=r.load(out/'open.json')
        data=checkpoint['body']
        assert r.digest(data)==checkpoint['sha256'] and data['model']==sig and data['step']==10
        h,pending,outstanding,req=[data[k] for k in ('h','pending','outstanding','request')]
        assert req is not None
        reader=Reader.restore(data['reader'],'bitmap',seed,b)

    def snapshot(t):
        data=dict(reader=reader.snapshot(),h=h,pending=pending,outstanding=outstanding,request=req,step=t,model=sig)
        return dict(body=data,sha256=r.digest(data))

    def frame(name,t):
        r.guard(out)
        idx=list(range(39)) if name!='receipt' or t in (10,15) else [2*t,2*t+1,32,33,34,35,38]
        raw=reader.read([keys[i] for i in idx])
        shown=[-2 if i in pending else x for i,x in zip(idx,raw)]
        rules=reader.person.transitions(init['questions']).tolist()
        send(outgoing,dict(name=name,stage=t,sha256=snapshot(t)['sha256'],idx=idx,raw=raw,shown=shown,rules=rules))

    if phase=='first':
        frame('birth',-1)
        lesson=receive(incoming)
        reader.person.teach_rules([x[:3] for x in lesson],[x[3] for x in lesson])
        frame('rules',-1)
        assert reader.teach(keys[:36],receive(incoming))
        frame('teach',-1)
    else:
        frame('waiting',10)
    for t in range(0 if phase=='first' else 10,16):
        r.guard(out)
        if req is None:
            pair,tie,claims=receive(incoming)
            req=r.plan(h,pair,tie,weights)
            req['claims']=claims
        if phase=='first' and t==10:
            r.dump(out/'open.json',snapshot(t))
            frame('waiting',t)
            return
        j=req['j']
        send(outgoing,req)
        y=receive(incoming)
        assert type(y) is int and y in (0,1)
        if y:
            assert reader.teach([keys[2*t+j]],[req['claims'][j]])
        outstanding.append(2*t+1-j)
        if r.decide(req,y):pending.append(outstanding[-1])
        h=r.update(h,req['pair'][j],y,weights)
        req=None
        frame('receipt',t)
    extra=receive(incoming)
    assert len(extra)==len(outstanding)==16
    corrections=[(keys[i],val) for i,val in zip(outstanding,extra) if val is not None]
    if corrections:
        assert reader.teach([k for k,v in corrections],[v for k,v in corrections])
    pending,outstanding=[],[]
    frame('settle',16)
    assert reader.teach(keys[36:38],receive(incoming))
    frame('continue',17)


def demonstrate(results,out):
    out.mkdir(parents=True,exist_ok=False)
    r.guard(out)
    seed=255000
    c=course(seed)
    env=world(seed)
    rows=r.scene(seed,'return')
    weights=r.load(results/'fit.json.gz')['models']
    shared=dict(seed=seed,weights={m:dict(weights=weights[m]['weights']) for m in r.DEPLOY},
                keys=c['keys'],questions=[x[:3] for x in env['novel']])
    trace,actions,processes=[],[],[]
    for phase in ('first','second'):
        r.guard(out)
        with subprocess.Popen([sys.executable,'-B',__file__,'--worker',phase,'--out',str(out)],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE) as child:
            try:
                processes.append(child.pid)
                dest,src=child.stdin,child.stdout
                send(dest,shared)
                if phase=='first':
                    trace.append(receive(src))
                    send(dest,env['train'])
                    trace.append(receive(src))
                    send(dest,c['old'][:36])
                    trace.append(receive(src))
                else:
                    assert receive(src)==trace[-1]
                for t in (range(11) if phase=='first' else range(10,16)):
                    pair,tie,truth=rows[t]
                    if t!=10 or phase=='first':
                        send(dest,[pair,tie,c['claims'][2*t:2*t+2]])
                    if t==10 and phase=='first':
                        trace.append(receive(src))
                        assert trace[-1]['name']=='waiting'
                        break
                    q=receive(src)
                    j=q['j']
                    assert q['pair']==pair and j in (0,1)
                    send(dest,truth[j])
                    frame=receive(src)
                    trace.append(frame)
                    idx=2*t+1-j
                    pause=frame['shown'][frame['idx'].index(idx)]==-2
                    assert pause==r.decide(q,truth[j])
                    actions.append(dict(request=q,y=truth[j],pause=pause,ok=bool(truth[j])))
                    print(t+1,'checked',c['keys'][2*t+j],'receipt',truth[j],
                          'wait' if q['wait'] else 'immediate','other',c['keys'][idx],
                          'pause' if pause else 'wrong' if truth[1-j] else 'keep',flush=True)
                if phase=='second':
                    unpaid=[2*i+1-a['request']['j'] for i,a in enumerate(actions)]
                    send(dest,[c['claims'][i] if rows[i//2][2][i%2] else None for i in unpaid])
                    trace.append(receive(src))
                    send(dest,c['old'][36:38])
                    trace.append(receive(src))
                dest.close()
                assert child.wait(timeout=30)==0
            except BaseException:
                if child.poll() is None:
                    child.kill()
                    child.wait()
                raise
        print(phase,child.pid,'closed',flush=True)
    assert processes[0]!=processes[1]
    reference=r.load(results/'life.json.gz')['traces']['bitmap']['frames']
    assert len(trace)==len(reference)==22 and len(actions)==16
    for frame,ref in zip(trace,reference,strict=True):
        assert all(frame[k]==ref[k] for k in ('name','idx','raw','shown','rules'))
        assert frame['sha256']==ref['snapshot']['sha256'] and frame['stage']==ref['snapshot']['body']['step']
    assert actions==[f['action'] for f in reference if f['name']=='receipt']
    assert r.load(out/'open.json')==reference[13]['snapshot']
    novel=[sum(v==q[3] for v,q in zip(f['rules'],env['novel'],strict=True)) for f in trace[1:]]
    wrong=sum(not a['pause'] and rows[i][2][1-a['request']['j']] for i,a in enumerate(actions))
    missed=sum(rows[i][2][1-a['request']['j']] for i,a in enumerate(actions))
    result=dict(seed=seed,frames=trace,actions=actions,novel=novel[0],retained=min(novel),
        checks=len(actions),extra=len(unpaid),waits=sum(a['request']['wait'] for a in actions),
        paused=sum(a['pause'] for a in actions),wrong=wrong,missed=missed,
        continued=sum(a==b for a,b in zip(trace[-1]['raw'][36:38],c['old'][36:38])))
    r.dump(out/'demo.json',result)
    r.dump(out/'processes.json',processes)
    print('verified 22 stages',out/'demo.json',flush=True)
    print({k:v for k,v in result.items() if k not in ('actions','frames')})


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('--worker',choices=('first','second'))
    cli.add_argument('--out',type=Path)
    cli.add_argument('--results',type=Path,default=r.HERE/'results')
    args=cli.parse_args()
    if args.worker:
        worker(args.worker,args.out)
    else:
        demonstrate(args.results,args.out or Path(tempfile.mkdtemp(prefix='SPORA-1189-'))/'person')
