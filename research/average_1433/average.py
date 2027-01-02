"""Read fixed T1432 snapshots; never teach or give the learner test feedback."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from prefix_1432.score import SEEDS,targets,canonical,masks
from blindread_1430.verify import encode,materials,physical
from stateonly_1420.train import read

CONDITIONS = ('clean','iid','block')
METHODS = ('stop','last','mean','margin','mismatch')


def ask(proc,obj):
    proc.stdin.write(encode(obj)+b'\n')
    proc.stdin.flush()
    return json.loads(proc.stdout.readline())


def margin(logits):
    s = np.sort(logits,axis=-1)
    return s[...,-1]-s[...,-2]


def evaluate(directory,seed,proc):
    doc = read(directory/f'{seed}.json.gz')
    model = read(ROOT/'stateonly_1420/results/fit.json')['models'][doc['weights']]
    packets,truth,code,fresh,x,expected = materials(seed)
    assert ask(proc,dict(public=model,packets=[packets[1]])) is True
    table = targets(seed)
    assert np.array_equal(table.reshape(16,4,8),truth)
    scores = {}
    states = {}
    for condition in CONDITIONS:
        arm = 'entropy_'+condition
        j = doc['arms'].index(arm)
        a,b = [v[j] for v in doc['record']['snapshots'][1:]]
        assert a['names']==b['names']
        older,newer = np.array(a['matrix']),np.array(b['matrix'])
        assert older.nbytes==16384
        def combine(old):
            return dict(names=b['names'],matrix=((newer+old)*.5).tolist())
        states[condition] = combine(older)
        options = dict(stop=a,last=b,mean=states[condition],mismatch=combine(np.roll(older,1,axis=0)))
        logits = {k:canonical(state,code,model['bank']) for k,state in options.items()}
        old,new = logits['stop'],logits['last']
        logits['margin'] = np.where((margin(old)>margin(new))[...,None],old,new)
        rows = {}
        for method in METHODS:
            correct,ok = masks(logits[method].argmax(-1),table)
            if method=='stop':
                prior = ok
            row = dict(pairs=int(ok.sum()),bad=int((~correct).sum()),full=int(correct.all((2,3)).sum()),
                       gained=int((ok&~prior).sum()),lost=int((prior&~ok).sum()))
            if method in options:
                state = options[method]
                answer, = ask(proc,dict(state=state,count=1))
                pred,full,bad = physical(state,model['bank'],code,truth,fresh,x)
                assert pred.tolist()==answer and full==row['full'] and bad==row['bad']
                answer_ok = pred==expected
                test = answer_ok[:192]&answer_ok[192:]
                if method=='stop':
                    start = test
                assert row['pairs']==test.sum() and row['gained']==(test&~start).sum() and row['lost']==(~test&start).sum()
                row['digest'] = hashlib.sha256(encode(answer)).hexdigest()
                if method in ('stop','last'):
                    ref = doc['scores'][arm][1 if method=='stop' else 2]
                    assert row['digest']==ref['answers']
            rows[method] = row
        scores[condition] = rows
    return dict(scores=scores,states=states)


def summary(worlds):
    totals,criteria = {},{}
    for c in CONDITIONS:
        groups = [x['scores'][c] for x in worlds.values()]
        totals[c] = {m:{k:sum(g[m][k] for g in groups) for k in ('pairs','bad','full','gained','lost')}
                     for m in METHODS}
        v = totals[c]
        criteria[c+'_no_drop'] = all(g['mean']['pairs']>=g['last']['pairs'] for g in groups)
        if c!='clean':
            criteria[c+'_benefit'] = v['mean']['pairs']>max(v['last']['pairs'],v['stop']['pairs'])
            criteria[c+'_less_loss'] = v['mean']['lost']<v['last']['lost']
    return dict(totals=totals,criteria=criteria,keep=all(criteria.values()))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    directory,dest = map(Path,sys.argv[1:])
    dest.mkdir(exist_ok=True)
    with subprocess.Popen([sys.executable,'-I','-B',str(ROOT/'blindread_1430/reader.py')],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        worlds = {str(s):evaluate(directory,s,proc) for s in SEEDS}
        proc.stdin.close()
        assert proc.wait(timeout=10)==0
    result = summary(worlds)
    result['worlds'] = worlds
    out = dest/'averages.json.gz'
    blob = gzip.compress(encode(result),mtime=0)
    if out.exists():
        assert out.read_bytes()==blob
    else:
        out.write_bytes(blob)
    print(result['criteria'],result['keep'])
