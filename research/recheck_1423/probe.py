"""Choose a question, then either take one feedback or take two and only teach on agreement."""
from pathlib import Path
import sys
import json
import subprocess
import numpy as np
from train import (ROOT,read,save,scenario,answers,labels,questions,candidates,channel,
                   ROUNDS,CHOICES,CHECKS,RULES,CONDITIONS,MAPS,POLICY_SEED)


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


def empty_state():
    return dict(names=[[[],[],[]] for _ in range(16)],matrix=np.zeros((16,32,4)).tolist())


def study(seed,rule,condition,index,model):
    _,truth,roles,_,_,queries = scenario(seed)
    code = labels(seed+500000)
    roles_c,obs_c = candidates(seed)
    flat = roles_c.reshape(-1,16,4)
    raw = questions(seed+14460000,flat,code,'extra')
    assert len(raw)==ROUNDS*CHOICES*16
    texts_c = np.array(raw).reshape(ROUNDS,CHOICES,16).tolist()
    y_c = answers(truth,flat,obs_c.reshape(-1,16,8)).reshape(ROUNDS,CHOICES,16)
    hit,delta = channel(seed,index)
    if condition=='clean':
        hit = np.zeros_like(hit)
    packet = packet_of(seed,roles,code)
    proc = subprocess.Popen([sys.executable,'-I','-B','-X','utf8',str(ROOT/'learner.py'),'--session'],
                            stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        state = empty_state()
        picks,checks,states,sizes,predictions,applied,conflicts = [],[],[],[],[],[],[]
        for r in range(ROUNDS):
            policy = dict(name='entropy',seed=POLICY_SEED+seed,round=r)
            reply = rpc(proc,dict(mode='select',public=model,questions=texts_c[r],
                                  observations=obs_c[r].tolist(),policy=policy))
            pick = reply['picks']
            assert len(pick)==16 and all(isinstance(k,int) and 0<=k<CHOICES for k in pick)
            picks.append(pick)
            chosen = [[texts_c[r][pick[i]][i] for i in range(16)]]
            chosen_obs = np.array([[obs_c[r][pick[i],i] for i in range(16)]])
            y = np.array([y_c[r,pick[i],i] for i in range(16)])
            row = [-1]*16
            conflict = [False]*16
            if rule=='once':
                fb = y.copy()
                for i in range(16):
                    if hit[r,i]:
                        fb[i] = (fb[i]+delta[r,i])%4
                row = fb.tolist()
            else:
                fb1 = y.copy()
                fb2 = y.copy()
                for i in range(16):
                    if hit[2*r,i]:
                        fb1[i] = (fb1[i]+delta[2*r,i])%4
                    if hit[2*r+1,i]:
                        fb2[i] = (fb2[i]+delta[2*r+1,i])%4
                for i in range(16):
                    if fb1[i]==fb2[i]:
                        row[i] = int(fb1[i])
                    else:
                        conflict[i] = True
            applied.append(row)
            conflicts.append(conflict)
            teach_mask = np.array([v>=0 for v in row])
            if teach_mask.any():
                request = dict(mode='teach',public=model,questions=chosen,
                               observations=chosen_obs.reshape(1,16,8).tolist(),feedback=[row])
                if rule=='twice':
                    request['mask'] = [teach_mask.tolist()]
                state = rpc(proc,request)
            if r+1 in CHECKS:
                checks.append(r+1)
                states.append(state)
                sizes.append(len(encode(state)))
                predictions.append(rpc(proc,dict(mode='read',public=model,state=state,
                                                 questions=packet,observations=queries.tolist())))
    finally:
        proc.stdin.close()
        proc.wait()
    return dict(seed=seed,rule=rule,condition=condition,index=index,rounds=ROUNDS,choices=CHOICES,checks=checks,
                picks=picks,applied=applied,conflicts=conflicts,states=states,sizes=sizes,predictions=predictions)


def run(dest,seed,rule,condition,index,fit):
    model = fit['models'][str(seed)]
    record = study(seed,rule,condition,index,model)
    save(dest,f'{seed}-{condition}-{index}-{rule}.json.gz',record)
    print('One recheck study',seed,condition,index,rule)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,unused1,seed,unused2,fit,rule,condition,index = sys.argv[1:]
    assert rule in RULES and condition in CONDITIONS
    index = int(index)
    assert 0<=index<(MAPS if condition=='noisy' else 1)
    run(Path(dest),int(seed),rule,condition,index,read(Path(fit)))
