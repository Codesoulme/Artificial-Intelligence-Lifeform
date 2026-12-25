"""Post-hoc. Change one inquiry to oldest, either lock or regenerate subsequent actions."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
from run1174 import old, env, params, guard, np


def experiment(dest):
    report = json.loads((dest/'report.json').read_bytes())
    seeds = report['seeds']
    assert seeds==list(range(225000,225128))
    model = params(report['fit'],'logged')
    data = {b:[] for b in old.ARMS}
    with gzip.open(dest/'events.jsonl.gz','rt') as f:
        worlds = [json.loads(next(f)) for _ in seeds]
        for line in f:
            arm,policy,s,q,h,detail = json.loads(line)
            if policy=='logged':
                assert s==seeds[len(data[arm])]
                data[arm].append((q,h,detail['own'][0]))
    order = np.array([w['order'] for w in worlds])
    result,examples = {},{}
    for arm,records in data.items():
        guard()
        q,h,policy = map(np.array,zip(*records))
        accept = np.unpackbits(policy.astype('u1'),axis=1,bitorder='little').reshape(len(worlds),32,2)
        _,k,m,y,_,_,cut = env.ledger(worlds,'alternate',[arm]*len(worlds))
        bits = (m==y).astype(int)
        if arm=='noise':
            bits[np.arange(len(seeds)),cut] ^= 1
        selected = np.take_along_axis(k,q[...,None],axis=2)[...,0]
        answer = np.take_along_axis(bits,q[...,None],axis=2)[...,0]
        assert np.array_equal(h,answer[:,:29])
        # Where both types occur and one was just requested, oldest is the other.
        # At t=0 both policies break ties with the public starting address.
        mask = np.ptp(k[:,:26],axis=2)>0
        mask[:,0] = False
        mask[:,1:] &= selected[:,1:26]==selected[:,:25]
        i,j = np.where(mask)
        pos = np.arange(len(i))
        candidate = (order[i,j,None]+np.arange(4))%4
        idx = (np.take_along_axis(k[i,j],candidate,axis=1)!=selected[i,j,None]).argmax(1)
        other = candidate[pos,idx]
        assert np.all(k[i,j,other]!=selected[i,j])
        start = cut[i]+(5 if arm=='return' else 3 if arm=='noise' else 0)
        def rollout(mode):
            choices = q[i].copy()
            costs = np.zeros((len(i),4),int)
            for d in range(7):
                t = j+d
                log = np.full((len(i),8),-1,dtype=np.int8)
                for age in range(8):
                    when = t-3-age
                    active = when>=0
                    ix = i[active],when[active],choices[active,when[active]]
                    log[active,age] = 2*k[ix]+bits[ix]
                wait = np.full((len(i),2),-1,int)
                for col in (0,1):
                    when = t-col-1
                    active = when>=0
                    wait[active,col] = k[i[active],when[active],choices[active,when[active]]]
                proposed,own,_,_ = old.decide(log,wait,k[i,t],order[i,t],0,'probe',model)
                if d==0:
                    assert np.array_equal(proposed,q[i,t])
                    assert np.array_equal(old.decide(log,wait,k[i,t],order[i,t],0,'oldest',model)[0],other)
                if mode=='baseline':
                    assert np.array_equal(proposed,q[i,t]) and np.array_equal(own,accept[i,t])
                elif d==0:
                    choices[pos,t] = other
                elif mode=='adaptive':
                    choices[pos,t] = proposed
                if d>=3:
                    pred = m[i,t] ^ ~np.take_along_axis(own,k[i,t],axis=1)
                    costs[:,d-3] = (pred!=y[i,t]).sum(1)
            return costs,choices
        factual,orig = rollout('baseline')
        fixed,_ = rollout('fixed')
        adaptive,changed = rollout('adaptive')
        assert np.array_equal(fixed[:,0],adaptive[:,0])
        step = j[:,None]+np.arange(3,7)
        main = (step>=start[:,None]+3)&(step<start[:,None]+8)
        # Only decisions at j+1 through j+3 can influence the four scored steps.
        early = np.any(changed[pos[:,None],j[:,None]+np.arange(1,4)]!=orig[pos[:,None],j[:,None]+np.arange(1,4)],axis=1)
        assert np.array_equal(fixed[~early],adaptive[~early])
        for name,subset in [('all',np.ones_like(main)),('window',main)]:
            selected_rows = subset.any(1)
            totals = [(cost*subset).sum(1) for cost in (factual,fixed,adaptive)]
            f,a = totals[1]-totals[0],totals[2]-totals[0]
            result[arm+'/'+name] = [int(selected_rows.sum()),int(4*subset.sum()),int((early&selected_rows).sum()),
                *[int(x.sum()) for x in totals],int((f*a<0).sum()),int((a<0).sum()),int((a>0).sum())]
            for direction in (-1,1):
                flips = np.flatnonzero((f*a<0)&(f*direction>0))
                if len(flips):
                    u = flips[0]
                    examples[f'{arm}/{name}/{direction}'] = dict(seed=seeds[i[u]],step=int(j[u]),
                        actual=orig[u,j[u]:j[u]+4].tolist(),new=changed[u,j[u]:j[u]+4].tolist(),
                        scores=[int(v[u]) for v in totals])
    source = hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    env.env.write(dest/'rollout.json',dict(results=result,examples=examples,source=source,
        columns=['opportunities','scored','early_requery','baseline','fixed','adaptive','opposite','adaptive_better','adaptive_worse']))
    print(result)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    experiment(Path(sys.argv[1]))
