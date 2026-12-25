"""Live transfer with correlated updates and a change of sources. A process stops before the ninth answer is available."""
import argparse,json,subprocess,sys,tempfile
from pathlib import Path
import run1194 as x
import planner1194 as planner
from individual import Reader, Backbone, public_seed, course, world


def send(f,value):
    f.write(x.encode(value)+b'\n');f.flush()


def get(f):
    data=f.readline()
    if not data:raise EOFError('unexpected end of demonstration')
    return json.loads(data)


def worker(out,first):
    src,dst=sys.stdin.buffer,sys.stdout.buffer
    seed,keys,questions,model=get(src)
    backbone=Backbone(public_seed(seed))
    if first:
        reader=Reader('bitmap',seed,backbone);s=planner.start(model);pending=[];unseen=[];q=None
    else:
        saved=x.load(out/'pending.json');b=saved['body']
        assert x.digest(b)==saved['sha256'] and b['seed']==seed and b['mode']=='bitmap' and b['step']==8
        reader=Reader.restore(b['memory'],'bitmap',seed,backbone)
        s,pending,unseen,q=[b[k] for k in ('relation','pending','unseen','request')]
        assert q is not None and s['model']==x.digest(model)

    def record(name,t,act=None):
        x.guard(out)
        b=dict(seed=seed,mode='bitmap',step=t,memory=reader.snapshot(),relation=s,request=q,pending=pending,unseen=unseen)
        snap=dict(body=b,sha256=x.digest(b));raw=reader.read(keys)
        if name=='waiting' and first:x.dump(out/'pending.json',snap)
        send(dst,dict(name=name,step=t,sha256=snap['sha256'],relation=s,raw=raw,
             shown=[-2 if i in pending else v for i,v in enumerate(raw)],
             rules=reader.person.transitions(questions).tolist(),action=act))

    if first:
        record('birth',-1);lesson=get(src)
        reader.person.teach_rules([v[:3] for v in lesson],[v[3] for v in lesson]);record('rules',-1)
        record('teach',-1,reader.teach(keys[:36],get(src)))
    else:record('waiting',8)
    for t in range(0 if first else 8,16):
        if q is None:
            pair,j,claims=get(src);q=planner.plan(t,pair,j,s,model);q.update(pair=pair,claims=claims)
        if first and t==8:
            record('waiting',8);return
        send(dst,q)
        y=get(src);ids=q['check'];assert len(y)==len(ids) and all(a in (0,1) for a in y)
        affirmed=[i for i,v in zip(ids,y) if v]
        ok=reader.teach([keys[2*t+i] for i in affirmed],[q['claims'][i] for i in affirmed]) if affirmed else None
        other=[2*t+i for i in (0,1) if i not in ids];unseen.extend(other)
        pauses=q['pause'] if len(ids)!=1 else [q['pause'][y[0]]]
        pending.extend(i for i,v in zip(other,pauses,strict=True) if v)
        act=dict(plan=q,answers=y,paused=pauses,ok=ok);s=planner.receive(s,q,y,model);q=None
        record('receipt',t,act)
    extra=get(src);assert len(extra)==len(unseen)==16
    changed=[i for i,v in zip(unseen,extra) if v is not None]
    ok=reader.teach([keys[i] for i in changed],[v for v in extra if v is not None]) if changed else None
    act=dict(extra=unseen,changed=changed,ok=ok)
    if ok is not False:unseen=[];pending=[]
    record('settle',16,act)
    record('continue',17,reader.teach(keys[36:38],get(src)))
    record('revise',18,reader.teach(keys[36:38],get(src)))


def demonstrate(out,results):
    out.mkdir(parents=True,exist_ok=False);seed=266001;arm='commonSwap';env=world(seed);c=course(seed)
    model=x.model(results);rows=x.scene(seed,arm);frames=[];pids=[];other=[]
    for phase in ('first','second'):
        x.guard(out);first=phase=='first'
        with subprocess.Popen([sys.executable,'-B',__file__,'--worker',phase,'--out',str(out)],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE) as child:
            try:
                pids.append(child.pid);dst,src=child.stdin,child.stdout
                send(dst,[seed,c['keys'],[q[:3] for q in env['novel']],model])
                if first:
                    frames.append(get(src));send(dst,env['train']);frames.append(get(src))
                    send(dst,c['old'][:36]);frames.append(get(src))
                else:assert get(src)==frames[-1]
                for t in (range(9) if first else range(8,16)):
                    pair,j,truth=rows[t]
                    if first or t!=8:send(dst,[pair,j,c['claims'][2*t:2*t+2]])
                    if first and t==8:
                        frames.append(get(src));assert frames[-1]['name']=='waiting';break
                    plan=get(src);ids=plan['check'];assert ids in x.INDICES and plan['pair']==pair
                    send(dst,[truth[i] for i in ids]);f=get(src);frames.append(f)
                    other.extend(2*t+i for i in (0,1) if i not in ids)
                    print(t+1,'checks',len(ids),'excess',f['relation']['excess'],'pause',f['action']['paused'],flush=True)
                if not first:
                    send(dst,[c['claims'][i] if rows[i//2][2][i%2] else None for i in other]);frames.append(get(src))
                    send(dst,c['old'][36:38]);frames.append(get(src))
                    send(dst,[(v+1)%4 for v in c['old'][36:38]]);frames.append(get(src))
                dst.close();assert child.wait(timeout=30)==0
            except BaseException:
                if child.poll() is None:child.kill();child.wait()
                raise
        print('closed',child.pid,flush=True)
    assert pids[0]!=pids[1]
    ref=x.load(results/'life1.json.gz')[str(seed)]['traces']['bitmap']['frames']
    assert len(frames)==len(ref)==23 and len(other)==16 and x.load(out/'pending.json')==ref[11]['snapshot']
    for v,f in zip(frames,ref,strict=True):
        assert all(v[k]==f[k] for k in ('name','action','raw','shown','rules'))
        sn=f['snapshot'];assert sn['sha256']==v['sha256']==x.digest(sn['body'])
        assert sn['body']['step']==v['step'] and sn['body']['relation']==v['relation']
    x.dump(out/'demo.json',dict(seed=seed,arm=arm,frames=frames));x.dump(out/'processes.json',pids)
    print('verified 23 stages',out/'demo.json',flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser();cli.add_argument('--worker',choices=['first','second']);cli.add_argument('--out',type=Path)
    cli.add_argument('--results',type=Path,default=x.HERE/'results');args=cli.parse_args()
    if args.worker:worker(args.out,args.worker=='first')
    else:demonstrate(args.out or Path(tempfile.mkdtemp(prefix='SPORA-1194-'))/'person',args.results)
