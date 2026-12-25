"""Independent scalar replay, including T1170 attribution and paired pass criteria."""
import gzip
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/'history_1170'
sys.path.insert(0,str(HERE.parent/'speed_1169'))
import experiment as env
import numpy as np
from person import digest

NAMES = ['locked','locked_short','plain','plain_short','mixed','mixed_short','table','latest','bayes']


def scalar(weights, c, bits):
    init, r, u, b, v, z = weights
    h = list(map(math.tanh,init[c]))
    for bit in bits:
        h = [math.tanh(sum(h[i]*r[i][j] for i in range(6))+(2*bit-1)*u[j]+b[j]) for j in range(6)]
    return sum(x*y for x,y in zip(h,v))+z[0]


def record(v):
    return int(len(set(v))>1), sorted(v)[1]


def address(row,start,t):
    for delta in range(4):
        i = (start+delta)%4
        if record(row[i])[0]==t%2:
            return i
    return start


def code(bits):
    return int('1'+''.join(str(x) for x in bits[-4:]),2)


def short(bits):
    return [0]*(len(bits)-1)+bits[-1:]


def check_fits(fit):
    for key,path in [('locked','report'),('locked_short','length')]:
        assert fit[key]==json.loads((PRIOR/'results'/(path+'.json')).read_bytes())['fit']
    worlds = env.worlds(range(219200,219712))
    for mode in ('plain','mixed'):
        n = np.zeros((2,2,32),int)
        y = np.zeros_like(n)
        queries,kinds,labels = [],[],[]
        for i,w in enumerate(worlds):
            q,k,a = [],[],[]
            hist = [[],[]]
            for t,row in enumerate(w['votes']):
                if t>=3:
                    hist[k[t-3]].append(a[t-3])
                j = address(row,w['order'][t],t)
                c,m = record(row[j])
                flip = i%4==3 or (i%4==1 and c==1) or (i%4==2 and c==0)
                if mode=='mixed' and i%16 in (7,15) and t>=w['cut']+(3 if i%16==7 else 6):
                    flip = False
                hit = int(m==(w['truth']['keep'][t][j]^int(flip and t>=w['cut'])))
                q.append(j);k.append(c);a.append(hit)
                for control,h in enumerate((hist[c],short(hist[c]))):
                    n[control,c,code(h)] += 1
                    y[control,c,code(h)] += hit
            queries.append(q);kinds.append(k);labels.append(a)
        for j,method in enumerate((mode,mode+'_short')):
            p = fit[method]
            assert p['probes']==digest([queries,kinds,labels])
            assert p['count']==n[j].tolist() and p['yes']==y[j].tolist()
            assert p['parameters']==67 and p['grad_max']<1e-7
            loss = 0.
            for c in (0,1):
                for h in range(1,32):
                    logit = scalar(p['weights'],c,list(map(int,bin(h)[3:])))
                    loss += n[j,c,h]*math.log1p(math.exp(logit))-y[j,c,h]*logit
            assert abs(loss/12288-p['loss'][1])<1e-10
    lookup = {}
    for c in (0,1):
        for h in range(1,32):
            bits = list(map(int,bin(h)[3:]))
            v = [int(scalar(fit[m]['weights'],c,short(bits) if m.endswith('_short') else bits)>=0) for m in NAMES[:6]]
            p = fit['mixed']
            v.extend([int(p['yes'][c][h]*2>=p['count'][c][h]),(bits or [1])[-1]])
            lookup[c,h] = v
    return lookup


def phase(t,c,cut,end,arrivals):
    if t<cut:
        return 0
    if t<end:
        return 1
    if t>=end+8:
        return 6
    if not sum(arrivals):
        return 2
    return 3+min(2,arrivals[c])


def retro(expected,lookup):
    totals = np.zeros((7,5),int)
    with gzip.open(PRIOR/'results/events.jsonl.gz','rt') as f:
        for seed in range(218000,218128):
            w = json.loads(next(f))
            assert w['seed']==seed
            cut = w['cut']
            rows = np.zeros_like(totals)
            arrived = [0,0]
            hist = [[],[]]
            for t,row in enumerate(w['votes']):
                if t>=3:
                    j = t-3
                    votes = w['votes'][j]
                    addr = address(votes,w['order'][j],j)
                    c,m = record(votes[addr])
                    hist[c].append(int(m==w['truth']['return'][j][addr]))
                    arrived[c] += int(j>=cut+5)
                for i,v in enumerate(row):
                    c,m = record(v)
                    target = int(m==w['truth']['return'][t][i])
                    a,b = (x!=target for x in lookup[c,code(hist[c])][:2])
                    rows[phase(t,c,cut,cut+5,arrived)] += [1,a,b,a and not b,b and not a]
            assert expected['worlds'][str(seed)]==rows.tolist()
            totals += rows
    assert expected['totals']==totals.tolist() and totals.sum(0).tolist()==[12288,5048,4662,501,115]


def check_row(w,key,answers,codes,packed,lookup,grid):
    lag,arm = key.split('/')
    lag = int(lag)
    cut = w['cut']
    end = cut+int(arm) if arm.isdigit() else 32
    hazard, noise = grid
    pending = []
    hist = [[],[]]
    arrived = [0,0]
    prob,last = [.5,.5],[None,None]
    score = [[0]*10 for _ in range(7)]
    assert len(codes)==len(w['votes'])==len(w['keep'])==32 and len(answers)==32-lag
    assert len(packed)==9 and all(len(a)==8 for a in packed)
    for t,row in enumerate(w['votes']):
        if t>=lag:
            j = t-lag
            c,hit = pending[j]
            assert answers[j]==hit
            hist[c].append(hit)
            arrived[c] += int(j>=end)
            p = prob[c]
            if last[c] is not None:
                for _ in range(j-last[c]):
                    p = p*(1-hazard)+(1-p)*hazard
            like = (1-noise) if hit else noise
            prob[c] = p*like/(p*like+(1-p)*(1-like))
            last[c] = j
        assert codes[t]==[code(v) for v in hist]
        decision = []
        for c in (0,1):
            actions = lookup[c,code(hist[c])]+[int(prob[c]>=.5)]
            assert actions==[(v[t//4]>>(2*(t%4)+c))&1 for v in packed]
            decision.append(actions)
        q = address(row,w['order'][t],t)
        assert q==w['query'][t]
        for j,v in enumerate(row):
            c,m = record(v)
            hit = int((m==w['keep'][t][j]) ^ (arm!='keep' and cut<=t<end))
            if j==q:
                pending.append((c,hit))
            if arm.isdigit():
                part = phase(t,c,cut,end,arrived)
            else:
                part = 0 if arm=='keep' or cut<=t<cut+8 else 6
            target = score[part]
            target[0] += 1
            for i,a in enumerate(decision[c],1):
                target[i] += int(a!=hit)
    assert sum(a[0] for a in score)==128
    if arm.isdigit():
        assert sum(a[0] for a in score[2:6])==32 and score[2][0]==4*lag
    return score


def audit(dest):
    r = json.loads((dest/'report.json').read_bytes())
    seeds = r['seeds']
    assert seeds in ([218999],list(range(219000,219128))) and r['columns']==['n']+NAMES
    lookup = check_fits(r['fit'])
    retro(r['retro'],lookup)
    ws,totals = {},{}
    waiting = {(str(lag)+'/'+arm,s) for lag in [1,3,5] for arm in ['keep','both','2','5','8'] for s in seeds}
    visible = {s:np.zeros(10,int) for s in seeds}
    full = np.zeros(10,int)
    with gzip.open(dest/'events.jsonl.gz','rt') as f:
        for w in env.worlds(seeds):
            s = w['seed']
            v = json.loads(next(f))
            assert (v['seed'],v['cut'])==(s,w['cut'])
            assert v['votes'][:24]==w['votes'] and v['order'][:24]==w['order'] and v['keep'][:24]==w['truth']['keep']
            ws[s] = v
        for line in f:
            key,s,ans,codes,packed,score = json.loads(line)
            waiting.remove((key,s))
            assert check_row(ws[s],key,ans,codes,packed,lookup,r['fit']['locked']['bayes'])==score
            totals.setdefault(key,np.zeros((7,10),int))[:] += score
            if key.split('/')[1].isdigit():
                visible[s] += np.sum(score[4:6],axis=0)
                full += np.sum(score[2:6],axis=0)
    assert not waiting and {k:v.tolist() for k,v in totals.items()}==r['totals']
    seen = np.stack(list(visible.values()))
    assert seen.sum(0).tolist()==r['seen'] and full.tolist()==r['window'] and full[0]==288*len(seeds)
    indices = np.random.default_rng(1171).integers(len(seeds),size=(5000,len(seeds)))
    gates = {'window': bool(full[5]<=full[3])}
    for i,m in enumerate(NAMES,1):
        if i==5:
            continue
        diff = seen[:,5]-seen[:,i]
        ci = np.percentile(diff[indices].mean(1),[2.5,97.5]).tolist()
        assert r['tests'][m]==dict(ci=ci,diff=int(diff.sum()),wins=int((diff<0).sum()),ties=int((diff==0).sum()))
        if i in (3,6,7,8,9):
            gates['seen/'+m] = ci[1]<0
    for key,value in totals.items():
        if not key.split('/')[1].isdigit():
            gates[key] = bool(value[0,5]<=value[0,3])
    assert gates==r['gates'] and (all(gates.values()) if len(seeds)>1 else None)==r['passed']
    print('scalar audit passed',len(seeds)*15*9,'trajectories and 128 prior worlds')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]))
