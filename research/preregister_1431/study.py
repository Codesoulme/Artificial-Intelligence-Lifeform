"""Replay both T1424 update orders. Run one seed per invocation."""
import gzip
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'robust_1424'
sys.path.insert(0,str(OLD))
from train import answers,candidates,channel,labels,questions,read,scenario,CHECKS,CONDITIONS,SEEDS
from audit import entropy4,step,KINDS


def process(path):
    return subprocess.Popen([sys.executable,'-I','-B',str(path)],stdin=subprocess.PIPE,stdout=subprocess.PIPE)


def send(proc, obj):
    proc.stdin.write(json.dumps(obj,allow_nan=False).encode()+b'\n')
    proc.stdin.flush()


def ask(proc,obj):
    send(proc,obj)
    return json.loads(proc.stdout.readline())


def replay(doc, roles, obs, code, bank, expected, corrected):
    tables = [[[],[],[]] for _ in range(16)]
    matrix = np.zeros((16,32,4))
    r = [1.]*16
    novel = penalty = 0
    peak = 0.
    for t,picks in enumerate(doc['picks']):
        for i,k in enumerate(picks):
            def names(a):
                return [code[i][j][v] for j,v in zip(KINDS,roles[t,a,i],strict=True)]
            tab = tables[i]
            scores = [entropy4(names(a),tab,matrix[i],bank,obs[t,a,i]) for a in range(8)]
            assert 0<=k<8 and scores[k]>=max(scores)-1.e-9, (t,i,k,scores)
            y = doc['applied'][t][i]
            assert y==expected[t,k,i]
            x = obs[t,k,i]
            chosen = list(zip(KINDS,names(k),strict=True))
            new = any(word not in tab[j] for j,word in chosen)
            novel += int(new)
            for j,word in chosen:
                if word not in tab[j]:
                    tab[j].append(word)
            room,lamp,off,on = [tab[j].index(word) for j,word in chosen]
            addr = (bank@matrix[i]).argmax(1)[8*room:8*room+8]
            prediction = x[addr[on if x[4+addr[4+lamp]] else off]]
            agree = (corrected and new) or y==prediction
            penalty += int(new and not agree)
            r[i] = min(1.,max(.2,.9*r[i]+.1*float(agree)))
            step(matrix[i],bank,room,lamp,off,on,x,y,r[i])
        if corrected:
            assert r==doc['weights'][t]
        if t+1 in CHECKS:
            snapshot = doc['states'][CHECKS.index(t+1)]
            assert tables==snapshot['names']
            peak = max(peak,float(np.abs(matrix-snapshot['matrix']).max()))
            assert peak<1.e-9
    assert all(sorted(group)==sorted(code[i][j][:4]) for i,tab in enumerate(tables)
               for j,group in enumerate(tab))
    return dict(novel=novel,penalized=penalty,max_matrix_error=peak)


def run(seed):
    data = OLD/'results'
    model = read(data/'fit.json')['models'][str(seed)]
    bank = np.asarray(model['bank'])
    _,truth,test,_,_,queries = scenario(seed)
    correct = answers(truth,np.tile(test[384:],(2,1,1)),queries)
    code = labels(seed+500000)
    roles,obs = candidates(seed)
    flat = roles.reshape(-1,16,4)
    texts = np.array(questions(seed+14460000,flat,code,'extra')).reshape(32,8,16).tolist()
    y = answers(truth,flat,obs.reshape(-1,16,8)).reshape(32,8,16)
    raw = questions(seed+500000,test,code,'extra')
    packet = dict(questions=[raw[16*t:16*t+16] for t in range(384,416)],observations=queries.tolist())
    cases = {}
    for c in CONDITIONS:
        for m in range(1 if c=='clean' else 2):
            key = f'{seed}-{c}-{m}'
            expected = (y+channel(seed,c,m)[1][:,None,:])%4
            old = read(data/f'{key}-scaled.json.gz')
            original = replay(old,roles,obs,code,bank,expected,False)
            doc = dict(states=[],picks=[],weights=[],applied=[],predictions=[],checks=list(CHECKS))
            with process(HERE/'worker.py') as worker:
                send(worker,model)
                for t in range(32):
                    picks = ask(worker,[texts[t],obs[t].tolist()])
                    selected = expected[t,picks,np.arange(16)].tolist()
                    state = ask(worker,selected)
                    doc['picks'].append(picks)
                    doc['applied'].append(selected)
                    doc['weights'].append(state.pop('r'))
                    if t+1 in CHECKS:
                        doc['states'].append(state)
                worker.stdin.close()
                assert worker.wait(timeout=10)==0
            fixed = replay(doc,roles,obs,code,bank,expected,True)
            assert fixed['penalized']==0
            with process(HERE.parent/'blindread_1430/reader.py') as reader:
                assert ask(reader,dict(public=model,packets=[packet])) is True
                for state in doc['states']:
                    pred, = ask(reader,dict(state=state,count=1))
                    doc['predictions'].append(pred)
                reader.stdin.close()
                assert reader.wait(timeout=10)==0
            def score(d):
                p = np.asarray(d['predictions'])
                assert p.shape==(4,64,16) and p[-1].min()>=0
                good = p==correct
                return (good[:,:32]&good[:,32:]).sum((1,2)).tolist()
            cases[key] = dict(original=original,corrected=fixed,record=doc,
                plain=score(read(data/f'{key}-plain.json.gz')),scaled=score(old),fixed=score(doc))
    def gain(c):
        return sum(v['fixed'][-1]-v['plain'][-1] for k,v in cases.items() if '-'+c+'-' in k)
    gains = {c:gain(c) for c in CONDITIONS}
    checks = dict(integrity=True,clean=gain('clean')>=-10,d2=gain('d2')>=0,d4=gain('d4')>=20,d8=gain('d8')>=20)
    return dict(cases=cases,gains=gains,checks=checks,keep=all(checks.values()))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    seed = int(sys.argv[1])
    assert seed in SEEDS
    result = run(seed)
    dest = Path(sys.argv[2])
    dest.mkdir(exist_ok=True)
    b = json.dumps(result,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':')).encode()
    output = dest/f'{seed}.json.gz'
    compressed = gzip.compress(b,mtime=0)
    if output.exists():
        assert output.read_bytes()==compressed
    else:
        output.write_bytes(compressed)
    print(seed,result['gains'],result['keep'])
