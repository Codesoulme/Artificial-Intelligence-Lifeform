"""Sequential teaching, independent selection audit and scalar matrix replay."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from prepare import HERE, ROOT, HIST, save, read, origin, candidates, ask, send, labels
from retest_1440.study import ARMS, LANES, noise, answers
from switch_1434.study import step

POLICIES = ('first','entropy','diverge')


def target(doc,truth,arm):
    table = truth.copy()
    room,a,b = [np.array(doc[k]) for k in ('affected','first','second')]
    if arm.startswith(('swap','alias')):
        table[LANES,room,4+a] = truth[LANES,room,4+b]
        if arm.startswith('swap'):
            table[LANES,room,4+b] = truth[LANES,room,4+a]
    return table


def positions(state,code):
    return np.array([[[tab[h].index(s) for s in names[h][:4]] for h in range(3)]
                     for tab,names in zip(state['names'],code,strict=True)]).transpose(1,0,2)


def mixture(addresses,features,x):
    room,lamp,off,on = addresses.transpose(2,0,1)
    def weights(item):
        logits = features[LANES,room*8+item]
        exp = np.exp(logits-logits.max(-1,keepdims=True))
        return exp/exp.sum(-1,keepdims=True)
    gate = (weights(4+lamp)*x[:,:,4:]).sum(-1,keepdims=True)
    pans = (1-gate)*weights(off)+gate*weights(on)
    q = np.stack([(pans*(x[:,:,:4]==v)).sum(-1) for v in range(4)],-1)
    assert np.max(abs(q.sum(-1)-1))<1.e-12
    return q


def teach(proc,policy,state,table,roles,obs,parsed,delta,slots,bank):
    send(proc,state)
    memory = np.array(state['matrix'])
    old = memory.copy()
    initial = bank@memory
    picks,replies = [],[]
    stats = dict(available=0,selected=0,drift=0.,entropy=0.,rounded=0,near_boundary=0)
    for t in range(96):
        r,x = roles[t],obs[t]
        pick = np.array(ask(proc,[parsed[t],x.tolist()]))
        assert pick.shape==(16,) and ((0<=pick)&(pick<8)).all()
        chosen = r[pick,LANES]
        values = x[pick,LANES]
        y = (answers(table,chosen[None],values[None])[0]+delta[t])%4
        send(proc,y.tolist())
        # The verifier sees true coordinates only after the learner submits its choice.
        local = slots[[0,1,2,2],LANES[:,None],r]
        before = mixture(local,initial,x)
        now = mixture(local,bank@memory,x)
        distance = .5*np.abs(now-before).sum(2)
        entropy = -(now*np.log(now+1.e-12)).sum(-1)
        disagree = before.argmax(-1)!=now.argmax(-1)
        stats['available']+=int(disagree.any(0).sum())
        stats['selected']+=int(disagree[pick,LANES].sum())
        stats['drift']+=float(distance[pick,LANES].sum())
        stats['entropy']+=float(entropy[pick,LANES].sum())
        if policy=='first':
            assert not pick.any()
        else:
            main = distance if policy=='diverge' else np.zeros_like(distance)
            primary,secondary = (a*1.e9 for a in (main,entropy))
            expected = np.lexsort((-np.rint(secondary),-np.rint(primary)),axis=0)[0]
            # Different summation orders may place a value on opposite sides of a rounding boundary.
            ambiguous = (np.abs(primary%1-.5)<1.e-4)|(np.abs(secondary%1-.5)<1.e-4)
            stats['near_boundary']+=int(ambiguous.any(0).sum())
            if not np.array_equal(expected,pick):
                assert ambiguous[:,expected!=pick].any(0).all()
                assert ((main.max(0)-main[pick,LANES])<=1.001e-9).all()
                from policy import predict
                room,lamp,off,on = local.transpose(2,0,1)
                keys = bank[8*room[:,:,None]+np.stack((off,on,4+lamp),axis=2)]
                alternate = predict(keys,memory,x)
                previous = predict(keys,old,x)
                assert max(np.abs(alternate-now).max(),np.abs(previous-before).max())<1.e-12
                gap = np.abs(alternate-previous).sum(2)*.5e9 if policy=='diverge' else np.zeros_like(primary)
                h = -(alternate*np.log(alternate+1.e-12)).sum(2)*1.e9
                assert np.array_equal(pick,np.lexsort((-np.rint(h),-np.rint(gap)),axis=0)[0])
                stats['rounded']+=int((expected!=pick).sum())
        for i,k in enumerate(pick):
            step(memory[i],bank,*local[k,i],values[i],y[i],1.)
        picks.append(pick.tolist())
        replies.append(y.tolist())
    matrix = json.loads(proc.stdout.readline())
    gap = float(np.abs(memory-matrix).max())
    assert gap<1.e-9
    return dict(matrix=matrix,picks=picks,feedback=replies,stats=stats,gap=gap)


def run(seed,dest):
    from stateonly_1420.train import scenario
    doc,model = origin(seed)
    bank = np.array(model['bank'])
    base = read(dest/f'parsed-{seed}.json.gz')
    assert base['seed']==seed
    roles,obs = [v[:96] for v in candidates(seed+3210000)]
    code = labels(seed+500000)
    truth = scenario(seed)[1]
    noise_map = noise(seed+5710000)[:96,[0,2,0,2,0,2]]
    end = (read(ROOT/'equal_1441/results/scores.json.gz')['worlds'][str(seed)] if seed in HIST else
           read(ROOT/'trajectory_1442/results'/f'end-{seed}.json.gz'))
    assert end['seed']==seed
    results = {arm:{} for arm in ARMS}
    for policy in POLICIES:
        with subprocess.Popen([sys.executable,'-I','-B',str(HERE/'policy.py'),policy],stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as proc:
            send(proc,model)
            for j,arm in enumerate(ARMS):
                state = doc['record']['states'][-1][j]
                row = teach(proc,policy,state,target(doc,truth,arm),roles,obs,base['parsed'],noise_map[:,j],
                            positions(state,code),bank)
                if policy=='first':
                    assert row['feedback']==doc['results'][arm]['random']
                    assert row['matrix']==end['results'][arm]['random']['state']['matrix']
                if policy=='diverge':
                    assert row['picks'][0]==results[arm]['entropy']['picks'][0]
                results[arm][policy] = row
            proc.stdin.close()
            assert proc.wait(timeout=10)==0
    return dict(seed=seed,results=results)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    seed,dest = int(sys.argv[1]),Path(sys.argv[2])
    save(dest,f'learned-{seed}.json.gz',run(seed,dest))
