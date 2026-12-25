"""T1177 demonstration. The simulator sends replies only after the worker asks for sources."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import run1177 as run
from journey import Backbone, Person, public_seed, digest, encode, world


def send(stream,obj):
    stream.write(encode(obj)+b'\n')
    stream.flush()


def receive(stream):
    line = stream.readline()
    if not line:
        raise RuntimeError('unexpected end of worker protocol')
    return json.loads(line)


def worker(path,part):
    src = sys.stdin.buffer
    dest = sys.stdout.buffer
    info = receive(src)
    seed,keys,fit = info['seed'],info['keys'],info['fit']
    loc = run.keys(info)
    b = Backbone(public_seed(seed))
    def read_phase(name,**extra):
        state = p.state()
        output = dict(step=name,sha256=digest(state),rules=p.transitions(info['questions']).tolist(),
                      places=p.directions(keys).tolist(),**extra)
        send(dest,output)
    if part=='first':
        p = Person('core',seed,b)
        read_phase('birth')
        p.teach_rules([x[:3] for x in info['examples']],[x[3] for x in info['examples']])
        read_phase('rules')
        p.lesson(keys[:8],info['lesson'])
        read_phase('lesson')
        state = [1]*15
        for r in info['calibration']:
            state = run.observe(state,list(enumerate(r)),fit['rule'])
        p.lesson(loc,state+[2])
        read_phase('calibration')
    else:
        snap = json.loads(path.read_bytes())
        assert digest(snap['record'])==snap['digest']
        data = snap['record']
        assert data['context']==digest([seed,keys,fit])
        p = Person.restore(data['person'],data['sha256'],'core',seed,b)
        read_phase('restore')
    for t in (range(7) if part=='first' else range(6,12)):
        run.guard()
        if t==6 and part=='second':
            j,claim,q = data['pending']
            answers = [int(p.directions(loc[-1:])[0])]
            need = q[1:]
        else:
            j,claim,order = receive(src)
            state = p.directions(loc[:15]).tolist()
            q = run.decide('learn',state,fit,order)
            answers = []
            need = q[:1] if t==6 else q
        send(dest,dict(ask=need,t=t))
        answers.extend(receive(src))
        if t==6 and part=='first':
            assert len(answers)==1
            p.lesson(loc[-1:],answers)
            person = p.state()
            save = dict(person=person,sha256=digest(person),pending=[j,claim,q],context=digest([seed,keys,fit]))
            run.save(path,dict(record=save,digest=digest(save)))
            read_phase('pending',query=q)
            return
        assert len(answers)==3
        state = p.directions(loc[:15]).tolist()
        new = run.observe(state,list(zip(q,answers)),fit['rule'])
        changed = [i for i in range(15) if new[i]!=state[i]]
        edits,values = [loc[i] for i in changed],[new[i] for i in changed]
        if t==6:
            edits.append(loc[15]);values.append(2)
        if edits:
            p.lesson(edits,values)
        before = int(p.directions([keys[j]])[0])
        written = bool(sum(answers)>=2 and p.teach_places([keys[j]],[claim]))
        read_phase('message'+str(t),prior=before,query=q,answers=answers,written=written)
    p.lesson(keys[8:],receive(src))
    read_phase('continue')


def replay(directory,results,arm):
    report = json.loads((results/'report.json').read_bytes())
    seed = report['seeds'][0]
    reference = json.loads((results/'core.json').read_bytes())[arm+'/core']
    s = run.scene(seed,arm)
    scene = world(seed)
    shared = dict(seed=seed,keys=scene['keys'],questions=[v[:3] for v in scene['train']+scene['novel']],
                  fit={k:report['fit'][k] for k in ('rule','rates')})
    directory.mkdir(parents=True,exist_ok=False)
    path = directory/'snapshot.json'
    trace,processes,queries = [],[],[]
    for part in ('first','second'):
        run.guard()
        with subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--worker',part,'--snapshot',str(path)],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE) as child:
            try:
                processes.append(child.pid)
                first = part=='first'
                src,dest = child.stdout,child.stdin
                send(dest,dict(**shared,examples=scene['train'],lesson=scene['values'][:8],calibration=s['reports'][:4]) if first else shared)
                if first:
                    trace.extend(receive(src) for _ in range(4))
                else:
                    restored = receive(src)
                    assert restored['step']=='restore'
                    assert all(restored[k]==trace[-1][k] for k in ('sha256','rules','places'))
                for t in (range(7) if first else range(6,12)):
                    if first or t!=6:
                        send(dest,[*s['proposals'][t],s['order'][t]])
                    msg = receive(src)
                    ask = msg['ask']
                    assert msg['t']==t and len(ask)==(3 if t!=6 else 1 if first else 2)
                    assert len(set(ask))==len(ask) and set(ask)<=set(range(6))
                    queries.append([t,ask])
                    send(dest,[s['reports'][4+t][j] for j in ask])
                    trace.append(receive(src))
                if not first:
                    send(dest,scene['values'][8:])
                    trace.append(receive(src))
                dest.close()
                assert child.wait(timeout=15)==0
            except BaseException:
                if child.poll() is None:
                    child.kill();child.wait()
                raise
        print(part,'process',child.pid,'closed',flush=True)
    assert processes[0]!=processes[1]
    assert len(trace)==len(reference)==18
    for row,expected in zip(trace,reference):
        assert all(value==expected[k] for k,value in row.items()),row['step']
    assert sum(len(q) for _,q in queries)==36
    assert queries[6][1]+queries[7][1]==trace[10]['query']
    lessons = []
    for t,(j,claim) in enumerate(s['proposals']):
        v = trace[4+t+int(t>=6)]
        lessons.append(dict(index=t,key=scene['keys'][j],prior=v['prior'],claim=claim,true=s['signs'][t],
                            accepted=v['written'],error=int(v['written']!=s['signs'][t]),sources=v['query'],votes=v['answers']))
    score = lambda v:sum(y==x[3] for y,x in zip(v['rules'][96:],scene['novel']))
    data = dict(seed=seed,arm=arm,novel=score(trace[1]),retained=score(trace[-1]),
                continued=sum(a==b for a,b in zip(trace[-1]['places'][8:],scene['values'][8:])),
                checks=60,restore=restored,requests=queries,messages=lessons,trace=trace)
    run.save(directory/'demo.json',data)
    run.save(directory/'processes.json',processes)
    print('novel',data['novel'],'retained',data['retained'],'continued',data['continued'],'checks',data['checks'])
    for v in lessons:
        print(v['index'],v['sources'],v['votes'],'written' if v['accepted'] else 'held','ERROR' if v['error'] else 'ok')
    print('verified 18 stages',directory/'demo.json')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser()
    cli.add_argument('--worker',choices=['first','second'])
    cli.add_argument('--snapshot',type=Path)
    cli.add_argument('--results',type=Path,default=run.HERE/'results')
    cli.add_argument('--out',type=Path)
    cli.add_argument('--arm',choices=['stable','switch'],default='switch')
    args = cli.parse_args()
    if args.worker:
        worker(args.snapshot,args.worker)
    else:
        replay(args.out or Path(tempfile.mkdtemp(prefix='SPORA-1177-'))/'episode',args.results,args.arm)
