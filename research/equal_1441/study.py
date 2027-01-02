"""Given identical events, compare choosing an old decoder to updating the matrix."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from retest_1440.study import (SEEDS,ARMS,LANES,process,ask,materials,encode,read,ordered,noise,
                               answers,questions96,candidates,test)
from switch_1434.study import step

STREAMS = ('retry','random')
METHODS = ('last','soft','last_one','avg')


def score(proc,state,slots,roles,x,table,expected,affected,prior,avg=False):
    raw = ask(proc,state)
    rows = {}
    for name in (['last'] if avg else METHODS[:3]):
        address = ordered(raw[name]['address'],slots)
        pred = np.array(raw[name]['pred'])
        row,prior = test(address,pred,roles,x,table,expected,affected,prior)
        rows['avg' if avg else name] = row
    return rows,prior


def run(seed,src,worker,proc):
    doc = read(src/f'{seed}.json.gz')
    model = read(ROOT/'stateonly_1420/results/fit.json')['models'][doc['weights']]
    bank = np.asarray(model['bank'])
    packet,truth,code,fresh,both,_ = materials(seed)
    affected,one,two = [np.array(doc[k]) for k in ('affected','first','second')]
    options,obs = candidates(seed)
    raw = questions96(seed+14460000,options.reshape(-1,16,4),code,'extra')
    texts = np.asarray(raw).reshape(288,8,16)
    extra = seed+3210000
    r2,x2 = [v[:96,0] for v in candidates(extra)]
    q2 = np.array(questions96(extra+14460000,r2,code,'extra')).reshape(96,16)
    delta = noise(seed+5710000)[:96,[0,2,0,2,0,2]]
    result = {}
    peak = 0.
    for j,key in enumerate(ARMS):
        state = doc['record']['states'][-1][j]
        slots = np.array([[[tab[h].index(s) for s in names[h][:4]] for h in range(3)]
                          for tab,names in zip(state['names'],code,strict=True)]).transpose(1,0,2)
        table = truth.copy()
        if key.startswith(('swap','alias')):
            for i,r in enumerate(affected):
                table[i,r,4+one[i]] = truth[i,r,4+two[i]]
                if key.startswith('swap'):
                    table[i,r,4+two[i]] = truth[i,r,4+one[i]]
        x = np.tile(both[:192],(2,1,1))
        t,i = np.indices((192,16))
        x[t+192,i,4+table[i,fresh[:,:,0],4+fresh[:,:,1]]] ^= 1
        roles = np.tile(fresh,(2,1,1))
        expected = answers(table,roles,x)
        query = dict(questions=packet[1]['questions'],observations=x.tolist())
        assert ask(proc,dict(public=model,packet=query)) is True
        context = (slots,roles,x,table,expected,affected)
        base,prior = score(proc,state,*context,None)
        ref = doc['results'][key]
        for k,row in base.items():
            assert row==ref['scores'][k]
        selected = (np.arange(192,288)[:,None],np.array(doc['record']['picks'])[192:,j],LANES)
        streams = {'retry':(texts[selected],options[selected],obs[selected]),'random':(q2,r2,x2)}
        out = {}
        for name,(q,r,v) in streams.items():
            y = ref[name]
            assert np.array_equal((answers(table,r,v)+delta[:,j])%4,y)
            new = ask(worker,dict(public=model,state=state,questions=q.tolist(),x=v.tolist(),y=y))
            assert new['names']==state['names']
            memory = np.array(state['matrix'])
            for step_no in range(96):
                for lane in LANES:
                    indices = slots[[0,1,2,2],lane,r[step_no,lane]]
                    step(memory[lane],bank,*indices,v[step_no,lane],y[step_no][lane],1.)
            gap = float(np.abs(memory-new['matrix']).max())
            assert gap<1.e-9
            peak = max(gap,peak)
            avg = dict(names=state['names'],matrix=((np.array(state['matrix'])+new['matrix'])*.5).tolist())
            rows,_ = score(proc,new,*context,prior)
            avg_rows,_ = score(proc,avg,*context,prior,True)
            rows.update(avg_rows)
            rows['freeze'] = ref['scores'][name]
            out[name] = dict(scores=rows,state=new)
        result[key] = out
    return dict(results=result,peak_error=peak,seed=seed)


def summarize(worlds):
    output = {}
    for name in STREAMS:
        totals,criteria = {},{}
        for key in ARMS:
            group = [d['results'][key][name]['scores'] for d in worlds.values()]
            t = {m:{k:sum(v[m][k] for v in group) for k in group[0][m] if k!='digest'} for m in group[0]}
            totals[key] = t
            criteria[key+'_each'] = all(v['freeze']['pairs']>=v['last']['pairs'] for v in group)
            if not key.startswith('stable'):
                for k in ('focus','rest'):
                    criteria[key+'_'+k] = t['freeze'][k]>=t['last'][k]
        counts = {m:sum(t[m]['pairs'] for t in totals.values()) for m in (*METHODS,'freeze')}
        criteria['total'] = counts['freeze']>max(counts[m] for m in METHODS)
        output[name] = dict(totals=totals,counts=counts,criteria=criteria,keep=all(criteria.values()))
    return output


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    src,dest = map(Path,sys.argv[1:])
    with process(ROOT/'soft_1438/reader.py') as proc,process(HERE/'worker.py') as worker:
        worlds = {str(seed):run(seed,src,worker,proc) for seed in SEEDS}
        for child in (proc,worker):
            child.stdin.close()
            assert child.wait(timeout=10)==0
    result = dict(summary=summarize(worlds),worlds=worlds)
    dest.mkdir(exist_ok=True)
    out = dest/'scores.json.gz'
    data = gzip.compress(encode(result),mtime=0)
    if not out.exists():
        out.write_bytes(data)
    assert out.read_bytes()==data
    print([v['keep'] for v in result['summary'].values()])
