"""Matched stable and changed worlds. Learner never receives the target maps."""
import gzip
import json
import hashlib
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from prefix_1432.study import process,ask,send,noise,materials,physical,encode,candidates,questions96,answers,read
from prefix_1432.score import canonical,masks,targets
from audit import step

SEEDS = (841603,842621,843639,844657)
ARMS = [s+'_'+c for s in ('stable','shift') for c in ('clean','iid','block')]
LANES = np.arange(16)


def teach(public,text,obs,clean,changed,errors):
    states,picks,feedback = [],[],[]
    with process(HERE/'worker.py') as proc:
        send(proc,public)
        for t in range(288):
            k = np.array(ask(proc,[text[t],obs[t].tolist()]))
            assert k.shape==(6,16) and ((0<=k)&(k<8)).all()
            y = clean[t,k,LANES]
            if t>=192:
                y[3:] = changed[t,k[3:],LANES]
            reply = (y+errors[t])%4
            if t<192:
                assert (k[:3]==k[3:]).all() and (reply[:3]==reply[3:]).all()
            send(proc,reply.tolist())
            picks.append(k.tolist())
            feedback.append(reply.tolist())
            if t+1 in (192,288):
                snapshot = json.loads(proc.stdout.readline())
                if t+1==192:
                    assert snapshot[:3]==snapshot[3:]
                states.append(snapshot)
        proc.stdin.close()
        assert proc.wait(timeout=10)==0
    return dict(states=states,picks=picks,feedback=feedback)


def choice_scores(slots,obs,weights,bank):
    # Independent calculation: mix the two answer channels by expected lamp probability.
    a,b,c,d = np.maximum(slots,0).transpose(2,0,1)
    def probabilities(i):
        z = (bank[8*a+i][:,:,None,:]@weights).squeeze(2)
        p = np.exp(z-z.max(2,keepdims=True))
        return p/p.sum(2,keepdims=True)
    g = (probabilities(4+b)*obs[:,:,4:]).sum(2,keepdims=True)
    combined = (1-g)*probabilities(c)+g*probabilities(d)
    prob = np.stack([(combined*(obs[:,:,:4]==y)).sum(2) for y in range(4)],2)
    score = -(prob*np.log(prob+1.e-12)).sum(2)
    return np.where(slots.min(2)<0,np.log(4.),score)


def replay(j,doc,roles,obs,truth,alt,errors,bank,code):
    memory = np.zeros((16,32,4))
    ids = np.full((16,3,4),-1)
    names = [[[],[],[]] for _ in LANES]
    peak = 0.
    kinds = np.array([0,1,2,2])
    for t in range(288):
        k = np.asarray(doc['picks'][t][j])
        slots = ids[LANES[:,None],kinds,roles[t]]
        ent = choice_scores(slots,obs[t],memory,bank)
        assert (ent.max(0)-ent[k,LANES]<1.e-9).all()
        table = alt if j>=3 and t>=192 else truth
        for i,n in enumerate(k):
            role = roles[t,n,i]
            x = obs[t,n,i]
            a,b,c,d = role
            row = table[i,a]
            y = x[row[d if x[4+row[4+b]] else c]]
            fb = int((y+errors[t,j,i])%4)
            assert doc['feedback'][t][j][i]==fb
            for h,v in zip(kinds,role):
                if ids[i,h,v]<0:
                    ids[i,h,v] = len(names[i][h])
                    names[i][h].append(code[i][h][v])
            step(memory[i],bank,*ids[i,kinds,role],x,fb,1.)
        if t+1 in (192,288):
            saved = doc['states'][int(t+1==288)][j]
            assert (ids>=0).all() and saved['names']==names
            peak = max(peak,float(np.abs(memory-saved['matrix']).max()))
            assert peak<1.e-9
    return peak


def evaluate(proc,pair,public,code,fresh,x,table,affected):
    a,b = pair
    assert a['names']==b['names']
    avg = dict(names=a['names'],matrix=((np.asarray(a['matrix'])+b['matrix'])*.5).tolist())
    expected = answers(table,np.tile(fresh,(2,1,1)),x)
    assert (expected[:192]!=expected[192:]).all()
    slots = np.arange(4)[None,:]==affected[:,None]
    changed = fresh[:,:,0]==affected
    assert changed.sum()==768
    metrics = {}
    for key,state in [('stop',a),('last',b),('mean',avg)]:
        reply, = ask(proc,dict(state=state,count=1))
        pred,full,bad = physical(state,public['bank'],code,table,fresh,x)
        assert reply==pred.tolist()
        same = pred==expected
        pairs = same[:192]&same[192:]
        addr = canonical(state,code,public['bank']).argmax(-1)
        good,check = masks(addr,table.reshape(addr.shape))
        assert bad==(~good).sum() and full==good.all((2,3)).sum()
        assert (pairs.sum(0)==check.sum((1,2,3))).all()
        assert pairs[changed].sum()==check[slots].sum()
        if key=='stop':
            prior,old = pairs,check
        lost = int((prior&~pairs).sum())
        gained = int((~prior&pairs).sum())
        assert lost==(old&~check).sum() and gained==(~old&check).sum()
        metrics[key] = dict(pairs=int(pairs.sum()),focus=int(pairs[changed].sum()),
                            rest=int(pairs[~changed].sum()),gained=gained,lost=lost,
                            bad=bad,full=full,digest=hashlib.sha256(encode(reply)).hexdigest())
    metrics['oracle'] = metrics['last']['focus']+metrics['mean']['rest']
    return metrics


def run(seed):
    key = str(282000+1000*(SEEDS.index(seed)%2))
    model = read(ROOT/'stateonly_1420/results/fit.json')['models'][key]
    packets,truth,code,fresh,x,_ = materials(seed)
    assert np.array_equal(truth,targets(seed).reshape(truth.shape))
    affected = np.random.default_rng(92730000+seed).integers(4,size=16)
    alt = truth.copy()
    alt[LANES,affected,:4] = (alt[LANES,affected,:4]+1)%4
    assert (truth!=alt).sum()==64
    roles,obs = candidates(seed)
    flat = roles.reshape(-1,16,4)
    raw = questions96(seed+14460000,flat,code,'extra')
    texts = [[raw[t*128+k*16:t*128+k*16+16] for k in range(8)] for t in range(288)]
    errors = noise(seed)
    clean,changed = [answers(y,flat,obs.reshape(-1,16,8)).reshape(288,8,16) for y in (truth,alt)]
    doc = teach(model,texts,obs,clean,changed,errors)
    scores = {}
    with process(ROOT/'blindread_1430/reader.py') as proc:
        assert ask(proc,dict(public=model,packets=[packets[1]])) is True
        for j,name in enumerate(ARMS):
            pair = [s[j] for s in doc['states']]
            scores[name] = evaluate(proc,pair,model,code,fresh,x,truth if j<3 else alt,affected)
        proc.stdin.close()
        assert proc.wait(timeout=10)==0
    gap = max(replay(j,doc,roles,obs,truth,alt,errors,np.asarray(model['bank']),code) for j in range(6))
    return dict(seed=seed,weights=key,affected=affected.tolist(),arms=ARMS,peak_error=gap,scores=scores,record=doc)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    seed = int(sys.argv[1])
    result = run(seed)
    dest = Path(sys.argv[2])
    dest.mkdir(exist_ok=True)
    output = dest/f'{seed}.json.gz'
    b = gzip.compress(encode(result),mtime=0)
    if output.exists():
        assert output.read_bytes()==b
    else:
        output.write_bytes(b)
    print(seed,result['peak_error'])
