"""Post-hoc pending-decision check for the first wait after the original interruption."""
import argparse, subprocess, sys
from pathlib import Path
import run1189 as r
from individual import Reader, Backbone, public_seed, course, world


def body(reader,h,pending,outstanding,request,step,model):
    data=dict(reader=reader.snapshot(),h=h,pending=pending,outstanding=outstanding,
              request=request,step=step,model=model)
    return dict(body=data,sha256=r.digest(data))


def check(out,stage):
    r.guard(out)
    seed=255000
    weights=r.load(out/'fit.json.gz')['models']
    sig=r.digest([weights[m]['weights'] for m in r.DEPLOY])
    b=Backbone(public_seed(seed))
    if stage=='prepare':
        # Resume the real open request at step 11 and receive exactly one new bit.
        snapshot=r.load(out/'open.json')
        context=r.load(out/'context.json')
        y=context['receipt11']
        keys=context['keys']
        pair,tie,claims=context['next']
    else:
        snapshot=r.load(out/'pending.json')
        keys=r.load(out/'keys.json')
        y=int(stage)
    data=snapshot['body']
    assert snapshot['sha256']==r.digest(data) and data['model']==sig
    assert data['step']==(10 if stage=='prepare' else 11)
    reader=Reader.restore(data['reader'],'bitmap',seed,b)
    q=data['request']
    j=q['j']
    t=data['step']
    if stage!='prepare':assert q['wait'] and (q['conditional'][0]>.25)!=(q['conditional'][1]>.25)
    idx=2*t+j
    if y:assert reader.teach([keys[idx]],[q['claims'][j]])
    other=2*t+1-j
    pause=r.decide(q,y)
    pending=data['pending']+([other] if pause else [])
    outstanding=data['outstanding']+[other]
    h=r.update(data['h'],q['pair'][j],y,weights)
    settled=body(reader,h,pending,outstanding,None,t,sig)
    if stage=='prepare':
        req=r.plan(h,pair,tie,weights)
        req['claims']=claims
        assert req['wait']
        r.dump(out/'after11.json',settled)
        r.dump(out/'pending.json',body(reader,h,pending,outstanding,req,t+1,sig))
    else:
        raw=reader.read(keys)
        r.dump(out/f'branch{y}.json',dict(receipt=y,checked=keys[idx],other=keys[other],
            pause=pause,shown=-2 if pause else raw[other],raw=raw,snapshot=settled))


def run(results,out):
    out.mkdir(parents=True,exist_ok=False)
    seed=255000
    c=course(seed)
    rows=r.scene(seed,'return')
    saved=r.load(results/'open.json')
    weights=r.load(results/'fit.json.gz')['models']
    only=dict(models={m:dict(weights=weights[m]['weights']) for m in r.DEPLOY})
    context=dict(receipt11=rows[10][2][saved['body']['request']['j']],keys=c['keys'],
                 next=[rows[11][0],rows[11][1],c['claims'][22:24]])
    r.dump(out/'fit.json.gz',only)
    r.dump(out/'open.json',saved)
    r.dump(out/'context.json',context)
    r.dump(out/'keys.json',c['keys'])
    ids=[]
    for stage in ('prepare','0','1'):
        r.guard(out)
        with subprocess.Popen([sys.executable,'-B',__file__,'--out',str(out),'--stage',stage]) as child:
            ids.append(child.pid)
            assert child.wait()==0
    assert len(set(ids))==3
    ref=r.load(results/'life.json.gz')['traces']['bitmap']['frames']
    assert r.load(out/'after11.json')==ref[14]['snapshot']
    opened=r.load(out/'pending.json')
    q=opened['body']['request']
    assert q==ref[15]['action']['request']
    actual=rows[11][2][q['j']]
    branches=[r.load(out/f'branch{y}.json') for y in range(2)]
    assert branches[actual]['snapshot']==ref[15]['snapshot']
    assert branches[0]['pause']!=branches[1]['pause']
    assert all(z['raw'][22+1-q['j']]==c['old'][22+1-q['j']] for z in branches)
    assert branches[0]['raw']==ref[14]['raw']
    expected=ref[14]['raw'].copy()
    expected[22+q['j']]=q['claims'][q['j']]
    assert branches[1]['raw']==expected
    assert [branches[actual]['raw'][i] for i in ref[15]['idx']]==ref[15]['raw']
    r.dump(out/'fork.json',dict(actual=actual,step=12,opened=opened,branches=branches))
    r.dump(out/'processes.json',ids)
    print('step 12',ids,'received',actual,'pause if false/true',[z['pause'] for z in branches],flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('--results',type=Path,default=r.HERE/'results')
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--stage',choices=('prepare','0','1'))
    args=cli.parse_args()
    if args.stage:check(args.out,args.stage)
    else:run(args.results,args.out)
