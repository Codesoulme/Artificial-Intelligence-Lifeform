"""Counterfactual replay of two frozen readouts. There is no new network write."""
from pathlib import Path
import sys
from train import load,read,save,PERMS,transform,address


def alternatives(src,tgt):
    return [{x:transform(x,p) for x in tgt} for p in PERMS if sorted(transform(x,p) for x in tgt)==src]


def select(tgt,maps):
    def diversity(x):
        return sum(a[x]!=b[x] for a in maps for b in maps)
    return max(tgt,key=diversity)


def replay(tgt,maps,query,anchor,reply,mem):
    valid=[m for m in maps if anchor is None or m[anchor]==reply]
    def predict(x):
        options={mem[m[x]] for m in valid}
        return next(iter(options)) if len(options)==1 and options<={0,1} else None
    return [predict(x) for x in query]


def run(dest,seed,fit):
    steps=load(seed+'.json.gz')['groups'][0]['steps']
    result=[]
    for n,case in enumerate(fit['cases']):
        tgt,query=case['target'],case['query']
        maps=alternatives(fit['source'],tgt)
        anchor=select(tgt,maps)
        # Only the simulated teacher and diagnostic controls use the permutation.
        teacher={transform(x,PERMS[n]):x for x in fit['source']}
        answer=teacher[anchor]
        assert answer in (3,5)
        blocks=[]
        for t in (20,34):
            readings=[]
            for r in steps[t]['reads']:
                mem=[max(range(4),key=lambda k:a[k]+b[k]) for a,b in r['score'][:16]]
                def predict(a,b):
                    return replay(tgt,maps,query,a,b,mem)
                def use(pos):
                    return mem[pos] if mem[pos]<2 else None
                actions=dict(active=predict(anchor,answer),none=predict(None,None),
                             ideal=[use(teacher[x]) for x in query],naive=[use(x) for x in query],
                             swap=[use({1:3,3:1}.get(teacher[x],teacher[x])) for x in query],
                             bad=predict(anchor,8-answer))
                actions.update({'one'+str(i):predict(x,teacher[x]) for i,x in enumerate(tgt)})
                readings.append(dict(memory=mem,actions=actions))
            blocks.append(readings)
        result.append(dict(maps=[[m[x] for x in tgt] for m in maps],anchor=anchor,answer=answer,blocks=blocks))
    save(dest,seed+'.json.gz',result)
    print('Replayed frozen decisions',seed,len(result))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
