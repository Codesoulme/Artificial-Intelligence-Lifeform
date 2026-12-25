"""Worker receives only the current observation and the one measured answer due now."""
import json
import os
import sys
from pathlib import Path
from policy import tick, decide

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CORE=ROOT/'core/journey'
if not CORE.is_dir():
    CORE=ROOT/'github_core/core/journey'
sys.path.insert(0,str(CORE))
from person import Person, Backbone, public_seed, digest

KEYS=[15,37,72,79,88,93]
ANCHORS=[2,3,2,3]


def pack(p, pending, t, values):
    state=p.state()
    data=dict(person=state,person_sha=digest(state),pending=[v.copy() for v in pending],step=t,policy_sha=digest(values))
    return dict(data=data,sha=digest(data))


def restore(snap,seed,base,values):
    data=snap['data']
    if digest(data)!=snap['sha'] or data['policy_sha']!=digest(values) or data['step']!=12:
        raise ValueError('snapshot mismatch')
    p=Person.restore(data['person'],data['person_sha'],'core',seed,base)
    pending=[r.copy() for r in data['pending']]
    assert [row[0] for row in pending]==[9,10,11]
    return p,pending


def send(obj):
    print(json.dumps(obj,separators=(',',':'),allow_nan=False),flush=True)


def main():
    init=json.loads(input())
    seed,values=init['seed'],init['values']
    base=Backbone(public_seed(seed))
    if init['start']==0:
        p=Person('core',seed,base)
        p.lesson(KEYS,[2,2]+ANCHORS)
        pending=[]
    else:
        p,pending=restore(init['snap'],seed,base,values)
        damaged=json.loads(json.dumps(init['snap']))
        damaged['data']['pending'][0][1]^=1
        try:
            restore(damaged,seed,base,values)
        except ValueError:
            pass
        else:
            raise AssertionError('pending query corruption accepted')

    def read():
        levels=p.directions(KEYS).tolist()
        assert levels[2:]==ANCHORS
        return levels[:2]

    send(dict(pid=os.getpid(),ppid=os.getppid(),snap=pack(p,pending,init['start'],values),levels=read(),
              base_bytes=base.size+base.index_size,personal_bytes=p.places.nbytes+p.gate.nbytes))
    for t in range(init['start'],init['start']+12):
        packet=json.loads(input())
        assert set(packet)=={'votes','first','feedback'}
        before=p.places.copy()
        state=read()
        row=tick(state,pending,t,packet['feedback'],packet['votes'],packet['first'],'trained',values,
                 read,lambda k,v:p.lesson([KEYS[k]],[v]))
        changed=(before!=p.places).any(axis=1).nonzero()[0].tolist()
        assert len(changed)<=1 and set(changed)<=set(KEYS[:2])
        reply=dict(row=row,changed=changed,snap=pack(p,pending,t+1,values))
        if t==11:
            # A separate, never reused copy changes the split class only.
            clone,_=restore(reply['snap'],seed,base,values)
            clone.lesson([KEYS[1]],[3-read()[1]])
            new=clone.directions(KEYS).tolist()
            assert new==[row['levels'][0],3-row['levels'][1]]+ANCHORS
            probe=[[0,0,0],[0,1,1],[1,0,0],[1,1,1]]
            results=[decide(v,pending[1:],probe,0,'trained',values)[:2] for v in (read(),new[:2])]
            assert [a^b for a,b in zip(results[0][0],results[1][0])]==[0,1,1,0]
            assert pack(p,pending,t+1,values)==reply['snap']
            reply['probe']=dict(votes=probe,results=results,clone=clone.state())
        send(reply)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    main()
