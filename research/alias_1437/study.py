"""Matched trajectories with unchanged, exchanged or shared lamp addresses."""
import gzip
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from switch_1434.study import (process,ask,send,noise,materials,answers,questions96,read,encode,candidates,
                               replay,masks,LANES)
from assignment_1436.study import ordered,HOT

SEEDS = (951701,952733,953765,954797)
ARMS = [a+'_'+b for a in ('stable','swap','alias') for b in ('clean','block')]


def teach(public,text,obs,labels,errors):
    picks,feedback,states = [],[],[]
    with process(ROOT/'switch_1434/worker.py') as worker:
        send(worker,public)
        for t in range(288):
            k = np.asarray(ask(worker,[text[t],obs[t].tolist()]))
            assert k.shape==(6,16) and ((0<=k)&(k<8)).all()
            table = np.arange(6)//2 if t>=192 else np.zeros(6,int)
            reply = (labels[table[:,None],t,k,LANES]+errors[t])%4
            if t<192:
                for q in (k,reply):
                    assert np.array_equal(q,np.tile(q[:2],(3,1)))
            picks.append(k.tolist())
            feedback.append(reply.tolist())
            send(worker,reply.tolist())
            if t+1 in (192,288):
                snap = json.loads(worker.stdout.readline())
                assert len(snap)==6
                if t+1==192:
                    assert snap[:2]==snap[2:4]==snap[4:]
                states.append(snap)
        worker.stdin.close()
        assert worker.wait(timeout=10)==0
    return dict(states=states,picks=picks,feedback=feedback)


def evaluate(proc,model,pair,packet,code,table,fresh,base,affected):
    t,i = np.indices((192,16))
    flip = base.copy()
    flip[t,i,4+table[i,fresh[:,:,0],4+fresh[:,:,1]]] ^= 1
    assert ((flip!=base).sum(-1)==1).all()
    x = np.concatenate([base,flip])
    roles = np.tile(fresh,(2,1,1))
    expected = answers(table,roles,x)
    assert (expected[:192]!=expected[192:]).all()
    assert ask(proc,dict(public=model,packet=dict(questions=packet['questions'],observations=x.tolist()))) is True
    state = pair[1]
    raw = ask(proc,dict(old=state,last=state,use_last=np.ones((16,4),bool).tolist()))
    slots = np.array([[[tab[h].index(name) for name in labels[h][:4]] for h in range(3)]
                      for tab,labels in zip(state['names'],code,strict=True)]).transpose(1,0,2)
    logits = (np.array(model['bank'])@state['matrix']).reshape(16,4,2,4,4)
    focus = fresh[:,:,0]==affected
    metrics = {}
    for method in ('last','last_one'):
        reply = raw[method]
        index = np.array(reply['address'])
        if method=='last_one':
            assert (np.sort(index,-1)==np.arange(4)).all()
            val = np.take_along_axis(logits,index[...,None],-1).sum(-2).squeeze(-1)
            assert np.max(np.abs(val-(logits.reshape(16,4,2,16)@HOT.T).max(-1)))<1.e-10
        else:
            assert np.array_equal(index,logits.argmax(-1))
        addr = ordered(index,slots)
        pred = answers(addr.reshape(16,4,8),roles,x)
        assert pred.tolist()==reply['pred']
        good,check = masks(addr,table.reshape(16,4,2,4))
        same = pred==expected
        pairs = same[:192]&same[192:]
        assert np.array_equal(check.sum((1,2,3)),pairs.sum(0))
        assert check[LANES,affected].sum()==pairs[focus].sum()
        if method=='last':
            prior,old = pairs,check
        assert (check&~old).sum()==(pairs&~prior).sum() and (~check&old).sum()==(~pairs&prior).sum()
        metrics[method] = dict(pairs=int(pairs.sum()),focus=int(pairs[focus].sum()),rest=int(pairs[~focus].sum()),
                               bad=int((~good).sum()),gain=int((pairs&~prior).sum()),loss=int((~pairs&prior).sum()),
                               bad_lamps=int((~good[LANES,affected,1]).sum()),
                               digest=hashlib.sha256(encode(reply['pred'])).hexdigest())
    return metrics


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
    # Adapt each lane group to the old replay API: groups 3..5 switch after 192.
    scores = {}
    gap = 0.
    with process(ROOT/'assignment_1436/reader.py') as proc:
        for j,arm in enumerate(ARMS):
            table = tables[j//2]
            sj = 3 if j>=2 else 0
            view = {k:[[line[j]]*(sj+1) for line in series] for k,series in doc.items()}
            err = np.repeat(errors[:,j:j+1],sj+1,axis=1)
            gap = max(gap,replay(sj,view,roles,obs,truth,table,err,np.asarray(model['bank']),code))
            pair = [s[j] for s in doc['states']]
            scores[arm] = evaluate(proc,model,pair,packets[1],code,table,fresh,x[:192],affected)
            if j>=4:
                assert scores[arm]['last_one']['focus']<=576
        proc.stdin.close()
        assert proc.wait(timeout=10)==0
    return dict(seed=seed,weights=key,affected=affected.tolist(),first=one.tolist(),second=two.tolist(),
                peak_error=gap,arms=ARMS,record=doc,scores=scores)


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
