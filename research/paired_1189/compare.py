"""Supplementary replay of identical feedback into three existing Person controls."""
import argparse, sys
from pathlib import Path
import run1189 as r
from individual import Backbone, public_seed, course, world
from person import Person, digest

ARMS = ('table','online','frozen')


def journey(out,seed,arm,backbone,weights,checkpoint=None):
    env = world(seed)
    c = course(seed)
    keys, old, claims = c['keys'], c['old'], c['claims']
    rows = r.scene(seed,'return')
    sig = r.digest([weights[m]['weights'] for m in r.DEPLOY])
    frames = []
    shared = backbone if arm=='frozen' else None
    if checkpoint is None:
        person = Person(arm,seed,shared)
        h, pending, outstanding, req = r.initial(), [], [], None
    else:
        data = checkpoint['body']
        assert r.digest(data)==checkpoint['sha256'] and data['model']==sig and data['step']==10
        person = Person.restore(data['state'],digest(data['state']),arm,seed,shared)
        h, pending, outstanding, req = data['h'], data['pending'].copy(), data['outstanding'].copy(), data['request']
        assert req is not None

    def record(name,t,action=None):
        r.guard(out)
        state = person.state()
        body = dict(state=state,h=h,pending=pending.copy(),outstanding=outstanding.copy(),
                    request=req,step=t,model=sig)
        raw = person.directions(keys).tolist()
        rules = person.transitions([v[:3] for v in env['novel']]).tolist()
        frames.append(dict(name=name, snapshot=dict(body=body,sha256=r.digest(body)), action=action,
                           rules=rules,raw=raw,shown=[-2 if i in pending else x for i,x in enumerate(raw)]))

    if checkpoint is None:
        record('birth',-1)
        person.teach_rules([v[:3] for v in env['train']],[v[3] for v in env['train']])
        record('rules',-1)
        person.lesson(keys[:36],old[:36])
        record('teach',-1,dict(ok=person.events[-1]['written']))
    for t in range(10 if checkpoint else 0,16):
        pair,tie,truth = rows[t]
        if req is None:
            req = r.plan(h,pair,tie,weights)
            req['claims'] = claims[2*t:2*t+2]
        if t==10 and checkpoint is None:
            record('waiting',t)
        j = req['j']
        i = 2*t+j
        y = truth[j]
        if y:
            person.lesson([keys[i]],[req['claims'][j]])
        outstanding.append(2*t+1-j)
        pause = r.decide(req,y)
        if pause:
            pending.append(outstanding[-1])
        h = r.update(h,pair[j],y,weights)
        action = dict(request=req,y=y,pause=pause,ok=bool(y and person.events[-1]['written']))
        req = None
        record('receipt',t,action)
    changed = [i for i in outstanding if rows[i//2][2][i%2]]
    if changed:
        person.lesson([keys[i] for i in changed],[claims[i] for i in changed])
    ok = not changed or person.events[-1]['written']
    unverified = outstanding.copy()
    if ok:
        outstanding, pending = [], []
    record('settle',16,dict(unverified=unverified,changed=changed,ok=ok))
    person.lesson(keys[36:38],old[36:38])
    record('continue',17,dict(ok=person.events[-1]['written']))
    return dict(frames=frames,personal=person.gate.nbytes+person.places.nbytes)


def score(seed,frames):
    c = course(seed)
    rows = r.scene(seed,'return')
    truth = [c['claims'][i] if rows[i//2][2][i%2] else c['old'][i] for i in range(32)]
    target = [q[3] for q in world(seed)['novel']]
    novel = [sum(a==b for a,b in zip(frame['rules'],target,strict=True)) for frame in frames[1:]]
    first, last = frames[2]['raw'],frames[-1]['raw']
    before = frames[-3]
    assert before['snapshot']['body']['step']==15 and len(before['shown'])==39
    checked = [2*t+frame['action']['request']['j'] for t,frame in enumerate(f for f in frames if f['name']=='receipt')]
    missed = [i for i in range(32) if i not in checked and c['old'][i]!=truth[i]]
    control = [i for i in range(32,36) if first[i]==c['old'][i]]
    # Four-layer reference saves only probed locations on intermediate steps.
    def at(frame,i):
        return frame['raw'][frame.get('idx',list(range(39))).index(i)]
    damaged = sum(at(frame,i)!=first[i] for i in control for frame in frames if frame['name']=='receipt')
    shown = before['shown'][:32]
    wrong = sum(x!=-2 and x!=y for x,y in zip(shown,truth))
    paused = shown.count(-2)
    settled = frames[-2]['raw']
    return dict(novel=novel[0], retained=min(novel[1:]), initial=sum(a==b for a,b in zip(first[:36],c['old'][:36])),
                control=len(control), damaged=damaged, paused=paused, missed=len(missed), wrong=wrong,
                checked_wrong=sum(shown[i]!=truth[i] for i in checked),
                false_adopted=sum(before['raw'][i]==c['claims'][i] and first[i]!=c['claims'][i]
                                  for i in range(32) if truth[i]==c['old'][i]),
                raw=wrong+.25*paused,waits=sum(int(f['action']['request']['wait']) for f in frames if f['name']=='receipt'), paid_correct=sum(x==y for x,y in zip(settled[:36],truth+c['old'][32:36])),
                continued=sum(last[i]==c['old'][i] for i in (36,37)),
                final=sum(x==y for x,y in zip(last[:38],truth+c['old'][32:])),unknown=last[-1]==-1,
                snapshot=len(r.encode(frames[13]['snapshot'])))


def main(out, stage):
    r.guard(out)
    model = r.load(out/'fit.json.gz')
    assert not model['pilot']
    weights = model['models']
    seed = 255000
    backbone = Backbone(public_seed(seed))
    if stage=='compare':
        results = {m:journey(out,seed,m,backbone,weights) for m in ARMS}
        saved = {m:z['frames'][13]['snapshot'] for m,z in results.items()}
        r.dump(out/'comparison.json.gz',results)
        r.dump(out/'control_checkpoint.json',saved)
    elif stage=='restart':
        saved = r.load(out/'control_checkpoint.json')
        resumed = {m:journey(out,seed,m,backbone,weights,saved[m]) for m in ARMS}
        r.dump(out/'control_resume.json.gz',resumed)
    else:
        results = r.load(out/'comparison.json.gz')
        saved = r.load(out/'control_checkpoint.json')
        resumed = r.load(out/'control_resume.json.gz')
        ref = r.load(out/'life.json.gz')
        assert ref['seed']==seed and ref['course']==course(seed)
        frames = ref['traces']['bitmap']['frames']
        assert len(frames)==22
        report = {'bitmap':score(seed,frames),'gate_table':score(seed,ref['traces']['table']['frames'])}
        for m,z in results.items():
            assert z['frames'][13]['snapshot']==saved[m]
            assert z['frames'][14:]==resumed[m]['frames'] and z['personal']==resumed[m]['personal']
            for ref_frame,frame in zip(frames,z['frames'],strict=True):
                assert ref_frame['name']==frame['name']
                snap=frame['snapshot']
                assert snap['sha256']==r.digest(snap['body'])
                for field in ('step','model','h','request'):
                    assert ref_frame['snapshot']['body'][field]==snap['body'][field]
                if frame['name']=='receipt':
                    for field in ('request','y','pause'):
                        assert frame['action'][field]==ref_frame['action'][field]
                    for field in ('pending','outstanding'):
                        assert ref_frame['snapshot']['body'][field]==snap['body'][field]
            report[m]=dict(score(seed,z['frames']),personal=z['personal'],restart=True)
        r.dump(out/'controls.json',report)
        print(report,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    cli.add_argument('--stage',required=True,choices=('compare','restart','score'))
    args=cli.parse_args()
    main(args.out,args.stage)
