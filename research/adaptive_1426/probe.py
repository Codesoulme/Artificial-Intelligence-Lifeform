"""Choose with entropy; teach from one slot, three-slot majority, or conflict-triggered re-query."""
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
        slot_feedback,agree_rows,consumed = [],[],[]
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

            def slot_value(i,j):
                return int((feedback[i]+delta[3*r+j,i])%4 if hit[3*r+j,i] else feedback[i])

            first = [slot_value(i,0) for i in range(16)]
            if rule=='adaptive':
                agree = rpc(proc,dict(mode='agree',public=model,questions=chosen,
                                      observations=chosen_obs.reshape(1,16,8).tolist(),
                                      feedback=[first]))['agree'][0]
                assert len(agree)==16 and all(v in (0,1) for v in agree)
            else:
                agree = [-1]*16
            row_fb, row_use = [], []
            for i in range(16):
                if rule=='single':
                    row_fb.append([first[i],-1,-1])
                    row_use.append(first[i])
                elif rule=='triple':
                    values = [slot_value(i,j) for j in range(3)]
                    counts = [values.count(v) for v in values]
                    row_fb.append(values)
                    row_use.append(values[counts.index(max(counts))] if max(counts)>=2 else -1)
                else:
                    if agree[i]==1:
                        row_fb.append([first[i],-1,-1])
                        row_use.append(first[i])
                    else:
                        values = [first[i],slot_value(i,1),slot_value(i,2)]
                        counts = [values.count(v) for v in values]
                        row_fb.append(values)
                        row_use.append(values[counts.index(max(counts))] if max(counts)>=2 else -1)
            per_round = sum(1 for v in row_fb if v[0]>=0) + sum(1 for v in row_fb if v[1]>=0) + sum(1 for v in row_fb if v[2]>=0)
            if rule=='single':
                assert per_round==16
            elif rule=='triple':
                assert per_round==48
            else:
                assert per_round==16+2*agree.count(0)
            consumed.append(per_round)
            slot_feedback.append(row_fb)
            agree_rows.append(agree)
            applied.append(row_use)
            state = rpc(proc,dict(mode='teach',public=model,questions=chosen,
                                  observations=chosen_obs.reshape(1,16,8).tolist(),
                                  feedback=[list(row_use)]))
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
                picks=picks,applied=applied,slot_feedback=slot_feedback,agree=agree_rows,consumed=consumed,
                states=states,sizes=sizes,predictions=predictions)


def run(dest,seed,rule,condition,index,fit):
    model = fit['models'][str(seed)]
    record = study(seed,rule,condition,index,model)
    save(dest,f'{seed}-{condition}-{index}-{rule}.json.gz',record)
    print('One adaptive study',seed,condition,index,rule)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,unused1,seed,fit,rule,condition,index = sys.argv[1:]
    assert rule in RULES and condition in CONDITIONS
    index = int(index)
    assert 0<=index<(1 if condition=='clean' else MAPS)
    run(Path(dest),int(seed),rule,condition,index,read(Path(fit)))
