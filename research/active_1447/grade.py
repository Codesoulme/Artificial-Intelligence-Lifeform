"""Evaluate each endpoint in a fresh Chinese readout process, without training feedback."""
import sys
from pathlib import Path

import numpy as np

from prepare import ROOT,HIST,origin,save,read,ask
from learn import POLICIES,positions,target
from retest_1440.study import materials,ordered,ARMS,LANES,answers,test
from peers_1444.study import worker


def grade(seed,dest,reader):
    pre,model = origin(seed)
    bank = np.array(model['bank'])
    learned = read(dest/f'learned-{seed}.json.gz')
    assert learned['seed']==seed
    packet,truth,code,fresh,both,_ = materials(seed)
    ref = (read(ROOT/'equal_1441/results/scores.json.gz')['worlds'][str(seed)] if seed in HIST else
           read(ROOT/'trajectory_1442/results'/f'end-{seed}.json.gz'))
    affected = np.array(pre['affected'])
    roles = np.tile(fresh,(2,1,1))
    result = {}
    for j,arm in enumerate(ARMS):
        state = pre['record']['states'][-1][j]
        slots = positions(state,code)
        table = target(pre,truth,arm)
        x = np.tile(both[:192],(2,1,1))
        t,i = np.indices((192,16))
        x[t+192,i,4+table[i,fresh[:,:,0],4+fresh[:,:,1]]] ^= 1
        expected = answers(table,roles,x)
        assert (expected[:192]!=expected[192:]).all()
        query = dict(questions=packet[1]['questions'],observations=x.tolist())
        assert ask(reader,dict(public=model,packet=query)) is True
        old = np.array(state['matrix'])
        mats = {'old':old}
        for name in POLICIES:
            last = np.array(learned['results'][arm][name]['matrix'])
            mats[name+'_last'] = last
            mats[name+'_avg'] = (old+last)*.5
        addr = {k:(bank@v).argmax(-1).reshape(16,4,8) for k,v in mats.items()}
        pred = ask(reader,dict(names=state['names'],addresses={k:v.tolist() for k,v in addr.items()}))
        scores = {}
        baseline = None
        for key,z in addr.items():
            canonical = ordered(z.reshape(16,4,2,4),slots)
            args = (canonical,np.array(pred[key]),roles,x,table,expected,affected)
            row,baseline = test(*args,baseline)
            if key=='old':
                assert row==pre['results'][arm]['scores']['last']
            else:
                policy,method = key.split('_')
                if policy=='first':
                    assert row==ref['results'][arm]['random']['scores'][method]
                if key=='first_avg':
                    _,control = test(*args,None)
                if method=='avg':
                    rel,_ = test(*args,control)
                    row.update(vs_gain=rel['gain'],vs_loss=rel['loss'])
            scores[key]=row
        result[arm]=scores
    return dict(seed=seed,results=result)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    seed,dest = int(sys.argv[1]),Path(sys.argv[2])
    with worker('read') as proc:
        doc = grade(seed,dest,proc)
        proc.stdin.close()
        assert proc.wait(timeout=10)==0
    save(dest,f'graded-{seed}.json.gz',doc)
