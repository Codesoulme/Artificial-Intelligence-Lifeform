"""Ask for a choice first, then hand that item's feedback (clean or damaged) to the next teaching step."""
from pathlib import Path
import sys
import json
import subprocess
import numpy as np
from train import (ROOT,read,save,scenario,answers,labels,questions,candidates,damage,
                   ROUNDS,CHOICES,CHECKS,METHODS,CONDITIONS,POLICY_SEED)


def encode(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf8')


def rpc(proc,request):
    proc.stdin.write(encode(request)+b'\n')
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError('learner session closed')
    return json.loads(line)


def packet_of(seed,roles,code):
    raw = questions(seed+500000,roles,code,'extra')
    assert len(raw)==448*16
    return [raw[16*r:16*r+16] for r in range(384,416)]*2


def study(seed,method,condition,model):
    _,truth,roles,_,_,queries = scenario(seed)
    code = labels(seed+500000)
    roles_c,obs_c = candidates(seed)
    flat = roles_c.reshape(-1,16,4)
    raw = questions(seed+14460000,flat,code,'extra')
    assert len(raw)==ROUNDS*CHOICES*16
    texts_c = np.array(raw).reshape(ROUNDS,CHOICES,16).tolist()
    y_c = answers(truth,flat,obs_c.reshape(-1,16,8)).reshape(ROUNDS,CHOICES,16)
    hit,delta = damage(seed)
    packet = packet_of(seed,roles,code)
    proc = subprocess.Popen([sys.executable,'-I','-B','-X','utf8',str(ROOT/'learner.py'),'--session'],
                            stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        state = None
        picks,checks,states,sizes,predictions = [],[],[],[],[]
        for r in range(ROUNDS):
            policy = dict(name='entropy' if method=='active' else method,seed=POLICY_SEED+seed,round=r)
            reply = rpc(proc,dict(mode='select',public=model,questions=texts_c[r],
                                  observations=obs_c[r].tolist(),policy=policy))
            pick = reply['picks']
            assert len(pick)==16 and all(isinstance(k,int) and 0<=k<CHOICES for k in pick)
            picks.append(pick)
            chosen = [[texts_c[r][pick[i]][i] for i in range(16)]]
            chosen_obs = np.array([[obs_c[r][pick[i],i] for i in range(16)]])
            feedback = np.array([[y_c[r,pick[i],i] for i in range(16)]])
            if condition=='noisy':
                for i in range(16):
                    if hit[r,i]:
                        feedback[0,i] = (feedback[0,i]+delta[r,i])%4
            state = rpc(proc,dict(mode='teach',public=model,questions=chosen,
                                  observations=chosen_obs.reshape(1,16,8).tolist(),feedback=feedback.tolist()))
            if r+1 in CHECKS:
                checks.append(r+1)
                states.append(state)
                sizes.append(len(encode(state)))
                predictions.append(rpc(proc,dict(mode='read',public=model,state=state,
                                                 questions=packet,observations=queries.tolist())))
    finally:
        proc.stdin.close()
        proc.wait()
    applied = hit.astype(int).tolist() if condition=='noisy' else np.zeros((ROUNDS,16),dtype=int).tolist()
    return dict(seed=seed,method=method,condition=condition,rounds=ROUNDS,choices=CHOICES,checks=checks,
                picks=picks,applied=applied,states=states,sizes=sizes,predictions=predictions)


def run(dest,seed,method,condition,fit):
    model = fit['models'][str(seed)]
    record = study(seed,method,condition,model)
    save(dest,f'{seed}-{condition}-{method}.json.gz',record)
    print('One damaged-feedback study',seed,condition,method)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,unused1,unused2,seed,unused3,fit,method,condition = sys.argv[1:]
    assert method in METHODS and condition in CONDITIONS
    run(Path(dest),int(seed),method,condition,read(Path(fit)))
