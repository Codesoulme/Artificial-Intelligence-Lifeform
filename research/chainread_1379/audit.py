"""Audit the loss using finite differences and chain outputs using products of gate weights."""
from pathlib import Path
import sys

import numpy as np
from train import ROOT, read, batch, loss_gradient

ADDRESSES = [5,0,3,2,1,4]
LENGTHS = [1,2,4,16,64,256,1024]


def parameters(weights, discrete):
    values = np.asarray(weights)
    scores = values[:36].reshape(6,6)
    if discrete:
        lookup = np.eye(6)[np.argmax(scores,axis=1)]
    else:
        probabilities = np.exp(scores)
        lookup = probabilities / probabilities.sum(axis=1,keepdims=True)
    return lookup, values[36:]


def objective(weights, rows):
    address, direction = parameters(weights,False)
    states = np.asarray([row[0] for row in rows])
    examples = np.asarray([row[1:] for row in rows])
    symbols = np.einsum('ij,njk->nik',address,np.eye(4)[states])
    sample = np.arange(len(rows))
    def value(column):
        return symbols[sample,examples[:,column],examples[:,-1]]
    def gate(column):
        probability = 1/(1+np.exp(-symbols[sample,examples[:,column]]@direction))
        return np.where(examples[:,column+2]==1,probability,1-probability)
    first = gate(1)
    second = gate(4)
    final = first*second*value(0)+(1-first)*second*value(2)+(1-second)*value(5)
    return -np.mean(np.log(final))


def verify_training(fit):
    rows = fit['rows']
    assert len(rows)==768 and set(fit['models'])=={'81791','81792','81793'}
    for memory,base,inner,other,side,outer,last,end,label in rows:
        assert len(set(memory[:3]))==3 and memory[1]!=0 and sum(memory[3:])%2==0
        assert sorted([base,other,last])==[1,3,4] and inner!=outer and {inner,outer}<={0,2,5}
        if memory[ADDRESSES[outer]]!=end:
            expected = last
        else:
            expected = base if memory[ADDRESSES[inner]]==side else other
        assert memory[ADDRESSES[expected]]==label
    random = np.random.default_rng(8561791)
    noisy = [row.copy() for row in rows]
    for facts in sorted({tuple(row[0][:3]) for row in rows}):
        indices = [i for i,r in enumerate(rows) if tuple(r[0][:3]) == facts]
        labels = random.permutation([rows[i][-1] for i in indices])
        for index,label in zip(indices,labels,strict=True):
            noisy[index][-1] = int(label)
    checks = {}
    for key,model in dict(fit['models'],shuffled=fit['shuffled']).items():
        inputs = noisy if key=='shuffled' else rows
        start = np.array(model['initial'])
        final = np.array(model['theta'])
        assert abs(objective(start,inputs)-model['curve'][0][1]) < 1e-10
        assert abs(objective(final,inputs)-model['curve'][-1][1]) < 1e-10
        if key=='shuffled':
            continue
        address, direction = parameters(final,True)
        checks[key+'/direction'] = bool(direction[0]<0 and direction[1]>0)
        checks[key+'/locations'] = np.array_equal(address,np.eye(6)[ADDRESSES])
    test = rows[:48]
    theta = np.array(fit['models']['81791']['initial'])
    loss, grad = loss_gradient(theta,batch(test))
    assert abs(objective(theta,test)-loss)<1e-10
    for i,eps in enumerate(1e-5*np.eye(40)):
        numerical = (objective(theta+eps,test)-objective(theta-eps,test))/2e-5
        assert abs(numerical-grad[i])<1e-7
    return checks


def read_memory(seed):
    path = ROOT.parent/'twinrole_1378'/'results'/(seed+'.json.gz')
    data = read(path)
    matrices = []
    for step in [data['steps'][8],*data['branches']]:
        matrices.append([record['reverse'][:6] for record in step['reads']])
    memory = np.asarray(matrices)
    assert np.all(memory[:,:,1]==0)
    for position in range(3):
        expected = memory[0].copy()
        expected[:,position+3] ^= 1
        assert np.array_equal(memory[position+1],expected)
    return memory


def queries(memory):
    rng = np.random.default_rng(8561792)
    random = rng.integers(0,3,(1024,48))
    options = rng.integers(0,2,(1024,48))
    fixed = np.broadcast_to(np.arange(48)%3,(1024,48))
    for key,ops in [('deep',random),('mixed',random),('repeat',fixed)]:
        chosen = memory[:,np.arange(48)//6,ops+3]
        side = options if key=='mixed' else chosen[0]
        yield key,ops,side,chosen


def predictions(memory,operators,sides,theta,hard,start,foil,person):
    address, branch = parameters(theta,hard)
    rows = np.einsum('ij,bnjk->bnik',address,np.eye(4)[memory])
    first = rows[:,person,np.array([1,4,3])[start]]
    second = rows[:,person,np.array([1,4,3])[foil]]
    logit = (rows@branch)[:,person,np.array([2,5,0])[operators]]
    if hard:
        right = (logit>0).astype(float)
    else:
        right = 1/(1+np.exp(-logit))
    chance = np.where(sides==1,right,1-right)
    weight = np.cumprod(chance,axis=1)[:,np.array(LENGTHS)-1,:,None]
    return (weight*first[:,None]+(1-weight)*second[:,None]).argmax(axis=-1)


def verify_seed(root,seed,fit,decisions):
    panels = {}
    raw = read(root/(seed+'.json.gz'))
    memory = read_memory(seed)
    assert np.array_equal(raw['memory'],memory) and raw['seed']==int(seed)
    models = {'initial': (fit['models']['81791']['initial'],True),
              'shuffled': (fit['shuffled']['theta'],True)}
    for key,model in fit['models'].items():
        models['hard'+key] = (model['theta'],True)
        models['soft'+key] = (model['theta'],False)
    assert set(raw['outputs'])==set(models)
    person = np.repeat(np.arange(8),6)
    start = np.tile([0,0,1,1,2,2],8)
    foil = np.tile([1,2,0,2,0,1],8)
    for family,operators,sides,chosen in queries(memory):
        estimates = {name:predictions(memory,operators,sides,theta,hard,start,foil,person)
                     for name,(theta,hard) in models.items()}
        for index,depth in enumerate(LENGTHS):
            number = seed+'/'+family+'/'+str(depth)
            escaped = (chosen[:,:depth]!=sides[:depth]).any(axis=1)
            target = memory[np.arange(4)[:,None],person,np.where(escaped,foil,start)]
            changed = np.not_equal(target[1:],target[0])
            metrics = {}
            for name,array in estimates.items():
                result = array[:,index]
                assert np.array_equal(result,raw['outputs'][name][family][str(depth)])
                correct = (result==target)
                combined = correct[0]&correct[1:]
                metrics[name] = dict(correct=int(correct.sum()),joint=int((correct.sum(axis=0)==4).sum()),
                                     moved=int((changed&combined).sum()),held=int((~changed&combined).sum()))
            panels[number] = dict(changed=int(changed.sum()),metrics=metrics)
            assert decisions[number]==dict(panels[number],truth=target.tolist())
    return panels


def audit(root):
    fit = read(root/'fit.json')
    checks = verify_training(fit)
    decisions = read(root/'decisions.json.gz')
    groups = {}
    for seed in ('282000','283000'):
        groups.update(verify_seed(root,seed,fit,decisions))
    assert set(decisions)==set(groups)
    for key in fit['models']:
        checks[key+'/deep'] = min(group['metrics']['hard'+key]['correct'] for group in groups.values())==192
        checks[key+'/soft'] = all(group['metrics']['soft'+key]['correct']==192
                                  for name,group in groups.items() if int(name.split('/')[-1])<16)
    for key in ('initial','shuffled'):
        checks[key+'/control'] = max(group['metrics'][key]['correct'] for name,group in groups.items()
                                     if name.endswith('/1024'))<192
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified shallow supervision, numerical derivatives, recorded reads and all chain decisions.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
