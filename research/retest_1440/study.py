"""Fresh paired worlds. Training follows T1437. Re-voting uses unmodified T1439 code."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from alias_1437.study import (ARMS,LANES,process,ask,materials,encode,read,ordered,masks,noise,
                              answers,questions96,candidates,teach,replay)
from votes_1439.study import test,prepare,reader,METHODS

SEEDS = (1062119,1063133,1064147,1065161)


def confirm(choice,observed,y,roles,slots,shift):
    same = observed==np.roll(y,shift,axis=0)[:,:,None]
    rooms = roles[:,:,0,None]==np.arange(4)
    totals = (rooms[:,:,:,None]&same[:,:,None,:]).sum(0)
    assert np.array_equal(totals,np.asarray(choice['votes'])[shift,LANES[:,None],slots[0]])
    mask = np.asarray(choice['choice'])[shift]
    canonical = mask[LANES[:,None],slots[0]]
    assert np.array_equal(canonical,totals.argmax(-1))
    return mask,canonical


def run(seed):
    key = str(282000+1000*(SEEDS.index(seed)%2))
    model = read(ROOT/'stateonly_1420/results/fit.json')['models'][key]
    packets,truth,code,fresh,x,_ = materials(seed)
    rng = np.random.default_rng(71230000+seed)
    affected,one = rng.integers(4,size=(2,16))
    two = (one+rng.integers(1,4,size=16))%4
    a,b = (LANES,affected,4+one),(LANES,affected,4+two)
    swap,alias = truth.copy(),truth.copy()
    swap[a],swap[b] = truth[b],truth[a]
    alias[a] = truth[b]
    assert (swap!=truth).sum()==32 and (alias!=truth).sum()==16
    tables = (truth,swap,alias)
    roles,obs = candidates(seed)
    flat = roles.reshape(-1,16,4)
    texts = questions96(seed+14460000,flat,code,'extra')
    texts = [[texts[t*128+k*16:t*128+k*16+16] for k in range(8)] for t in range(288)]
    labels = np.array([answers(table,flat,obs.reshape(-1,16,8)).reshape(288,8,16) for table in tables])
    errors = noise(seed)[:,[0,2,0,2,0,2]]
    doc = teach(model,texts,obs,labels,errors)
    extra = seed+3210000
    random_roles,random_x = [v[:96,0] for v in candidates(extra)]
    random_text = np.array(questions96(extra+14460000,random_roles,code,'extra')).reshape(96,16)
    delta = noise(seed+5710000)[:96,[0,2,0,2,0,2]]
    result = {}
    gap = 0.
    with process(ROOT/'soft_1438/reader.py') as proc,process(ROOT/'votes_1439/vote.py') as worker:
        for j,arm in enumerate(ARMS):
            table = tables[j//2]
            sj = 3 if j>=2 else 0
            view = {k:[[line[j]]*(sj+1) for line in series] for k,series in doc.items()}
            err = np.repeat(errors[:,j:j+1],sj+1,axis=1)
            gap = max(gap,replay(sj,view,roles,obs,truth,table,err,np.asarray(model['bank']),code))
            state = doc['states'][-1][j]
            slots = np.array([[[tab[h].index(s) for s in names[h][:4]] for h in range(3)]
                              for tab,names in zip(state['names'],code,strict=True)]).transpose(1,0,2)
            selected = (np.arange(192,288)[:,None],np.array(doc['picks'])[192:,j],LANES)
            seen = np.asarray(doc['feedback'])[192:,j]
            retry = (answers(table,roles[selected],obs[selected])+delta[:,j])%4
            independent = (answers(table,random_roles,random_x)+delta[:,j])%4
            tasks = {'matched':(np.asarray(texts)[selected],roles[selected],obs[selected],seen),
                     'retry':(np.asarray(texts)[selected],roles[selected],obs[selected],retry),
                     'random':(random_text,random_roles,random_x,independent)}
            votes = {}
            for name,(questions,_,values,y) in tasks.items():
                votes[name] = ask(worker,dict(public=model,state=state,texts=questions.tolist(),x=values.tolist(),y=y.tolist()))
            if j%2==0:
                assert votes['matched']==votes['retry']
            test_x = np.tile(x[:192],(2,1,1))
            t,i = np.indices((192,16))
            test_x[t+192,i,4+table[i,fresh[:,:,0],4+fresh[:,:,1]]] ^= 1
            query = dict(questions=packets[1]['questions'],observations=test_x.tolist())
            query_roles = np.tile(fresh,(2,1,1))
            expected = answers(table,query_roles,test_x)
            assert (expected[:192]!=expected[192:]).all()
            assert ask(proc,dict(public=model,packet=query)) is True
            raw = ask(proc,state)
            names = prepare(model,query)[0]
            pick = np.array([[reader.indices(state['names'][i],s,False)[0] for i,s in enumerate(line)] for line in names])
            assert np.array_equal(pick,slots[0,LANES,fresh[:,:,0]])
            addr = np.stack([ordered(raw[m]['address'],slots) for m in METHODS])
            pred = np.stack([raw[m]['pred'] for m in METHODS])
            old = None
            scores = {}
            for n,m in enumerate(METHODS):
                scores[m],old = test(addr[n],pred[n],query_roles,test_x,table,expected,affected,old)
            for name,(_,r,values,y) in tasks.items():
                observed = np.stack([answers(a.reshape(16,4,8),r,values) for a in addr],-1)
                for offset in range(2 if name=='matched' else 1):
                    mask,take = confirm(votes[name],observed,y,r,slots,offset)
                    option = np.tile(mask[LANES,pick],(2,1))
                    answer = np.take_along_axis(pred,option[None],axis=0)[0]
                    chosen = addr[take,LANES[:,None],np.arange(4)]
                    row,_ = test(chosen,answer,query_roles,test_x,table,expected,affected,old)
                    scores['shifted' if offset else name] = row
            result[arm] = dict(scores=scores,votes=votes,retry=retry.tolist(),random=independent.tolist())
        for child in (proc,worker):
            child.stdin.close()
            assert child.wait(timeout=10)==0
    return dict(seed=seed,weights=key,affected=affected.tolist(),first=one.tolist(),second=two.tolist(),
                peak_error=gap,arms=ARMS,record=doc,results=result)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    seed = int(sys.argv[1])
    result = run(seed)
    dest = Path(sys.argv[2])
    dest.mkdir(exist_ok=True)
    out = dest/f'{seed}.json.gz'
    data = gzip.compress(encode(result),mtime=0)
    if not out.exists():
        out.write_bytes(data)
    assert out.read_bytes()==data
    print(seed,result['peak_error'])
