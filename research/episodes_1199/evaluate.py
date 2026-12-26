"""A paired test of training diversity, cue reliability and receipt dependence."""
import argparse
import json
from pathlib import Path
import random
import time
import numpy as np
from teach import prior, MAPS, layout, fingerprint, guard, hashes, read_base, net, OPTIONS

# (reported name, shared training, personal method, cue intervention, receipt shift)
ARMS = [(m,'multi',m,'blind',0) for m in prior.MODES]+[
    ('oneFrozen','single','frozen','blind',0), ('oneFast','single','fast','blind',0),
    ('hint','multi','fast','right',0), ('swap','multi','fast','swap',0),
    ('oneHint','single','fast','right',0), ('oneSwap','single','fast','swap',0),
    ('shift','multi','fast','blind',1)]


def world(batch, index, axis):
    seed = 278100+batch*1000+index
    order = layout(random.Random(seed),33)
    rule = MAPS[8+8*batch+index]
    labels = [rule[q[axis]%8] for q in order]
    assert len(set(map(tuple,order)))==16
    return dict(seed=seed,axis=axis,rule=rule,teach=order[:8],feedback=labels[:8],test=order[8:],labels=labels[8:])


def cue(words,axis,kind):
    marker = {'blind':33,'right':34+axis,'swap':35-axis}[kind]
    return [[x,y,marker] for x,y,_ in words]


def read_only_check(p, teach, feedback, test, record):
    # After the sequential run, independently replay the whole support prefix
    # and issue all test queries read-only. No real probe labels enter either pass.
    def predict(dummy):
        source=np.array([[1]*8+[0]*8])
        answers=np.array([[y+1 for y in feedback]+[dummy]*8])
        data=(np.array([teach+test]),source,answers,source,8,OPTIONS)
        return net.forward(p,data,mode='exact')['scores'][0,8:]
    a,b=predict(1),predict(4)
    assert a.tobytes()==b.tobytes()
    z=np.asarray(record['snapshots'][-1]['new'])
    diff=float(np.abs(z-a).max())
    assert diff<=.0001 and np.array_equal(z.argmax(1),a.argmax(1)), diff
    return diff


def run_case(bases, w):
    results,times,checks={},{},{}
    for key,condition,method,kind,shift in ARMS:
        guard()
        p=bases[condition]
        teach,test=[cue(w[k],w['axis'],kind) for k in ('teach','test')]
        feedback=[(v+shift)%4 for v in w['feedback']]
        # No test labels, axis variable or rule are supplied to the learner.
        record,timing=prior.session(method,p,teach,feedback,test)
        if method=='fast':
            checks[key]=read_only_check(p,teach,feedback,test,record)
        results[key]=record
        times[key]=timing
    for field in ('stream','snapshots'):
        assert results['off'][field]==results['fast'][field]
    assert results['joint']['stream'][0]['state']['fast']==results['fast']['stream'][0]['state']['fast']
    for key,condition,method,kind,shift in ARMS:
        if method=='table':continue
        if kind=='blind':
            frozen=results['frozen' if condition=='multi' else 'oneFrozen']
            assert results[key]['snapshots'][0]['new']==frozen['snapshots'][0]['new']
            assert results[key]['stream'][0]['prediction']==frozen['stream'][0]['prediction']
    for key,which in [('fast','multi'),('oneFast','single')]:
        assert results[key]['stream'][0]['prediction']==prior.native(bases[which],w['teach'][0]).tolist()
    return dict(world=w,results=results,checks=checks),times


def evaluate(out,batch,index,folders):
    guard()
    out.mkdir(parents=True,exist_ok=False)
    bases={};ids={};cases=[];elapsed=[]
    for condition,folder in zip(('single','multi'),folders,strict=True):
        meta=json.loads((folder/'train.json').read_bytes())
        assert meta['condition']==condition and meta['seed']==278000+1000*batch and meta['end']==96
        assert meta['sources']==hashes()
        p=read_base(folder/'shared.npz')[0]
        for a in p.values():a.flags.writeable=False
        ids[condition]=fingerprint(p)
        assert ids[condition]==meta['finish'][0]
        bases[condition]=p
    for axis in (0,1):
        case,timing=run_case(bases,world(batch,index,axis))
        cases.append(case);elapsed.append(timing)
        assert {k:fingerprint(p) for k,p in bases.items()}==ids
        print(batch,index,axis,flush=True)
    prior.dump(out/'trace.json.gz',dict(batch=batch,index=index,shared=ids,cases=cases,arms=ARMS))
    prior.dump(out/'time.json',elapsed)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    cli.add_argument('batch',type=int,choices=(0,1))
    cli.add_argument('index',type=int,choices=range(8))
    cli.add_argument('folders',type=Path,nargs=2)
    a=cli.parse_args()
    evaluate(a.out,a.batch,a.index,a.folders)
