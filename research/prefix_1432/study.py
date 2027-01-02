"""Same-prefix synthetic online study and address audit."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT),str(ROOT/'robust_1424')]
from blindread_1430.verify import materials,physical,encode
from extend288_1429.train import candidates,questions96,answers,read
from audit import step,entropy4,KINDS

SEEDS = (631024,632051,633078,634105)
ARMS = [p+'_'+c for p in ('entropy','novel') for c in ('clean','iid','block')]


def noise(seed):
    rng = np.random.default_rng(91500000+seed)
    iid = (rng.random((288,16))<.25)*rng.integers(1,4,size=(288,16))
    block = np.zeros_like(iid)
    for t in (0,96,192):
        for i in range(16):
            seq = iid[t:t+96,i]
            errors = seq[seq!=0]
            start = t+int(rng.integers(97-len(errors)))
            block[start:start+len(errors),i] = errors
            assert np.array_equal(np.sort(seq),np.sort(block[t:t+96,i]))
    return np.stack([np.zeros_like(iid),iid,block]*2,1)


def process(path):
    return subprocess.Popen([sys.executable,'-I','-B',str(path)],stdin=subprocess.PIPE,stdout=subprocess.PIPE)


def send(proc,obj):
    proc.stdin.write(encode(obj)+b'\n')
    proc.stdin.flush()


def ask(proc,obj):
    send(proc,obj)
    return json.loads(proc.stdout.readline())


def train(model,texts,obs,y,delta):
    picks,labels,snaps = [],[],[]
    with process(HERE/'worker.py') as worker:
        send(worker,model)
        for t in range(288):
            choice = np.array(ask(worker,[texts[t],obs[t].tolist()]))
            assert choice.shape==(6,16) and ((0<=choice)&(choice<8)).all()
            reply = (y[t,choice,np.arange(16)]+delta[t])%4
            send(worker,reply.tolist())
            picks.append(choice.tolist())
            labels.append(reply.tolist())
            if (t+1)%96==0:
                snaps.append(json.loads(worker.stdout.readline()))
        worker.stdin.close()
        assert worker.wait(timeout=10)==0
    return dict(picks=picks,feedback=labels,snapshots=snaps)


def audit_arm(j,doc,truth,code,roles,obs,bank,delta):
    m = np.zeros((16,32,4))
    tabs = [[[],[],[]] for _ in range(16)]
    gap = 0.
    for t,choices in enumerate(doc['picks']):
        for i,k in enumerate(choices[j]):
            tab = tabs[i]
            options = [[code[i][kind][v] for kind,v in zip(KINDS,role,strict=True)] for role in roles[t,:,i]]
            if j<3:
                scores = [entropy4(a,tab,m[i],bank,x) for a,x in zip(options,obs[t,:,i],strict=True)]
                assert max(scores)-scores[k]<1.e-9,(t,i,k)
            else:
                unseen = [any(s not in tab[h] for h,s in zip(KINDS,a)) for a in options]
                assert k==int(np.argmax(unseen))
            x = obs[t,k,i]
            a,b,c,d = roles[t,k,i]
            row = truth[i,a]
            y = int(x[row[d if x[4+row[4+b]] else c]])
            fb = int((y+delta[t,j,i])%4)
            assert doc['feedback'][t][j][i]==fb
            slots = []
            for h,s in zip(KINDS,options[k]):
                if s not in tab[h]:
                    tab[h].append(s)
                slots.append(tab[h].index(s))
            step(m[i],bank,*slots,x,fb,1.)
        if (t+1)%96==0:
            state = doc['snapshots'][t//96][j]
            assert state['names']==tabs
            gap = max(gap,float(abs(m-state['matrix']).max()))
            assert gap<1.e-9
    return gap


def evaluate(model,doc,packet,truth,code,fresh,x,expected):
    scores = {}
    with process(ROOT/'blindread_1430/reader.py') as proc:
        assert ask(proc,dict(public=model,packets=[packet])) is True
        for j,arm in enumerate(ARMS):
            prior = None
            rows = []
            for t,snap in enumerate(doc['snapshots'],1):
                state = snap[j]
                reply, = ask(proc,dict(state=state,count=1))
                direct,full,bad = physical(state,model['bank'],code,truth,fresh,x)
                assert direct.tolist()==reply
                correct = direct==expected
                pairs = correct[:192]&correct[192:]
                row = dict(round=t*96,pairs=int(pairs.sum()),full=full,bad=bad,
                           lanes=pairs.sum(0).tolist(),answers=hashlib.sha256(encode(reply)).hexdigest())
                if prior is not None:
                    row.update(gained=int((pairs&~prior).sum()),lost=int((~pairs&prior).sum()))
                    assert row['pairs']==rows[-1]['pairs']+row['gained']-row['lost']
                prior = pairs
                rows.append(row)
            scores[arm] = rows
        proc.stdin.close()
        assert proc.wait(timeout=10)==0
    return scores


def run(seed):
    key = str((282000,283000)[SEEDS.index(seed)%2])
    model = read(ROOT/'stateonly_1420/results/fit.json')['models'][key]
    packets,truth,code,fresh,x,expected = materials(seed)
    roles,obs = candidates(seed)
    flat = roles.reshape(-1,16,4)
    raw = questions96(seed+14460000,flat,code,'extra')
    texts = [ [raw[t*128+k*16:t*128+k*16+16] for k in range(8)] for t in range(288)]
    y = answers(truth,flat,obs.reshape(-1,16,8)).reshape(288,8,16)
    delta = noise(seed)
    doc = train(model,texts,obs,y,delta)
    scores = evaluate(model,doc,packets[1],truth,code,fresh,x,expected)
    gaps = [audit_arm(j,doc,truth,code,roles,obs,np.array(model['bank']),delta) for j in range(6)]
    return dict(seed=seed,weights=key,arms=ARMS,scores=scores,peak_error=max(gaps),noise=delta[:,:3].tolist(),
                stream=hashlib.sha256(encode(texts)+encode(obs.tolist())).hexdigest(),record=doc)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    seed = int(sys.argv[1])
    result = run(seed)
    dest = Path(sys.argv[2])
    dest.mkdir(exist_ok=True)
    p = dest/f'{seed}.json.gz'
    b = gzip.compress(encode(result),mtime=0)
    if p.exists():
        assert p.read_bytes()==b
    else:
        p.write_bytes(b)
    print('paired world',seed,result['peak_error'])
