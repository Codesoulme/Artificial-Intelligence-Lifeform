"""Choose with entropy, take one slot or three independent slots (majority vote) of feedback."""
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


def study(seed,rule,condition,index,model):
    _,truth,roles,_,_,queries = scenario(seed)
    code = labels(seed+500000)
    roles_c,obs_c = candidates(seed)
    flat = roles_c.reshape(-1,16,4)
    raw = questions(seed+14460000,flat,code,'extra')
    assert len(raw)==ROUNDS*CHOICES*16
    texts_c = np.array(raw).reshape(ROUNDS,CHOICES,16).tolist()
    y_c = answers(truth,flat,obs_c.reshape(-1,16,8)).reshape(ROUNDS,CHOICES,16)
    hit,delta = channel(seed,condition,index)
    packet = packet_of(seed,roles,code)
    proc = subprocess.Popen([sys.executable,'-I','-B','-X','utf8',str(ROOT/'learner.py'),'--session'],
                            stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        state = None
        picks,checks,states,sizes,predictions,applied = [],[],[],[],[],[]
        slot_feedback = []
        for r in range(ROUNDS):
            policy = dict(name='entropy',seed=POLICY_SEED+seed,round=r)
            reply = rpc(proc,dict(mode='select',public=model,questions=texts_c[r],
                                  observations=obs_c[r].tolist(),policy=policy))
            pick = reply['picks']
            assert len(pick)==16 and all(isinstance(k,int) and 0<=k<CHOICES for k in pick)
            picks.append(pick)
            chosen = [[texts_c[r][pick[i]][i] for i in range(16)]]
            chosen_obs = np.array([[obs_c[r][pick[i],i] for i in range(16)]])
            feedback = np.array([y_c[r,pick[i],i] for i in range(16)])
            row_fb, row_use = [], []
            for i in range(16):
                if rule=='single':
                    values = [int((feedback[i]+delta[3*r+0,i])%4 if hit[3*r+0,i] else feedback[i]), -1, -1]
                    use = values[0]
                else:
                    values = [int((feedback[i]+delta[3*r+k,i])%4 if hit[3*r+k,i] else feedback[i]) for k in range(3)]
                    counts = [values.count(v) for v in values]
                    if max(counts)>=2:
                        use = values[counts.index(max(counts))]
                    else:
                        use = -1
                row_fb.append(values)
                row_use.append(use)
            slot_feedback.append(row_fb)
            applied.append(row_use)
            teach_fb = [list(row_use)]
            state = rpc(proc,dict(mode='teach',public=model,questions=chosen,
                                  observations=chosen_obs.reshape(1,16,8).tolist(),
                                  feedback=teach_fb))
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
                picks=picks,applied=applied,slot_feedback=slot_feedback,states=states,sizes=sizes,predictions=predictions)


def run(dest,seed,rule,condition,index,fit):
    model = fit['models'][str(seed)]
    record = study(seed,rule,condition,index,model)
    save(dest,f'{seed}-{condition}-{index}-{rule}.json.gz',record)
    print('One majority study',seed,condition,index,rule)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,unused1,seed,fit,rule,condition,index = sys.argv[1:]
    assert rule in RULES and condition in CONDITIONS
    index = int(index)
    assert 0<=index<(1 if condition=='clean' else MAPS)
    run(Path(dest),int(seed),rule,condition,index,read(Path(fit)))
