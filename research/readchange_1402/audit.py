"""Reconstruct ridge fits and scores independently from held-out logs."""
from itertools import permutations
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read
from learnupdate_1395.audit import data

SOURCE = ROOT.parent/'jointfast_1401/results'


def exam(seed,side):
    rng = np.random.default_rng(21050000+seed+side*100)
    x = rng.integers(0,4,size=(16,32,8))
    x[:,:,4:] &= 1
    both = np.tile(x,(1,2,1))
    flips = rng.integers(4,8,(16,32))
    for i,indices in enumerate(flips):
        for j,k in enumerate(indices):
            both[i,j+32,k] = 1-x[i,j,k]
    ops = np.tile(rng.integers(4,8,size=(16,32,127)),(1,2,1))
    leaves = np.tile(rng.integers(0,4,size=(16,32,128)),(1,2,1))
    def solve(table):
        physical = table.copy()
        physical[:,4:] += 4
        states = np.take_along_axis(both,physical[:,None,:],2)
        values = np.take_along_axis(states,leaves,2)
        bits = np.take_along_axis(states,ops,2)
        for width in (64,32,16,8,4,2,1):
            values = np.where(bits[:,:,width-1:2*width-1],values[:,:,1::2],values[:,:,::2])
        return values
    return lambda table:solve(table)[:,:,0]


def matrix(base,now):
    change = now-base
    channels = []
    for signal in (base,now,change):
        u = signal-np.sum(signal,axis=2,keepdims=True)/4
        length = np.sqrt(np.sum(u*u,axis=2,keepdims=True))
        winner = np.arange(4)==signal.argmax(2)[:,:,None]
        channels += [u/np.clip(length,1.e-12,None),winner.astype(float)]
    mag = np.log(np.clip(np.sqrt((change**2).sum(2,keepdims=True)),1.e-12,None))
    channels += [mag*channels[i] for i in (0,2,4)]
    return np.moveaxis(np.array(channels),0,-1)


def labels(seed):
    a,b,c = np.array(read(SOURCE/'fit.json')['targets'][str(seed)])
    return [a,np.c_[a,b],np.c_[c,b]]


def verify_fit(model,other):
    assert model['source']==other
    log = read(SOURCE/f'{other}.json.gz')
    base = np.array(log['initial']['scores'])
    targets = labels(other)
    blocks = [matrix(base,np.array(item['scores']))[:,:target.shape[1]]
              for item,target in zip(log['results']['joint']['history'],targets,strict=True)]
    x = np.concatenate(blocks,1).reshape(2560,9)
    assert np.allclose(x.mean(0),model['mean']) and np.allclose(np.maximum(1.e-9,x.std(0)),model['scale'])
    design = np.vstack(((x-model['mean'])/model['scale'],np.eye(9)))
    y = np.concatenate(targets,1)
    for name,t in [('learn',y),('shuffle',y[np.arange(16)-1])]:
        rhs = ((t[:,:,None]==np.arange(4)).astype(float)-.25).ravel()
        w = np.linalg.lstsq(design,np.r_[rhs,np.zeros(9)],rcond=None)[0]
        assert abs(w-model[name]).max()<1.e-8


def check_output(v,scores,method,n,blank):
    lookup = np.array(list(permutations(range(4))))
    for pos in range(0,24,4):
        s = scores[:,pos:pos+4]
        choices = v[:,pos:pos+4]
        value = np.take_along_axis(s,choices[:,:,None],axis=2)[:,:,0]
        if pos<n and method.endswith('_perm'):
            assert (np.sort(choices,axis=1)==np.arange(4)).all()
            costs = sum(s[:,j,lookup[:,j]] for j in range(4))
            assert abs(costs.max(1)-value.sum(1)).max()<1.e-8
        else:
            assert abs(value-s.max(2)).max()<1.e-8
            if method.startswith('delta'):
                no = (s==0).all(2)
                assert (choices[no]==blank[:,pos:pos+4][no]).all()


def audit(root):
    fits = read(root/'fit.json')
    rows,summary,checks = {},{},{}
    for seed,other in [(282000,283000),(283000,282000)]:
        model = fits[str(seed)]
        verify_fit(model,other)
        past = read(SOURCE/f'{seed}.json.gz')
        raw = read(root/f'{seed}.json.gz')
        assert raw['seed']==seed
        base = np.array(past['initial']['scores'])
        blank = base.argmax(2)
        target = labels(seed)
        maps = [data(21000000+seed+100*j,4)[0]%4 for j in (0,1)]
        questions = [exam(seed,j) for j in (0,1)]
        out = {}
        for kind in ('joint','early','late'):
            run = raw['results'][kind]
            for i,y in enumerate(target):
                n = y.shape[1]
                now = np.array(past['results'][kind]['history'][i]['scores'])
                a = (matrix(base,now)-model['mean'])/model['scale']
                score = dict(before=base,native=now,delta=now-base)
                for name in ('learn','shuffle'):
                    score[name] = np.sum(a*model[name],axis=3)
                for m in ('native','before','delta','learn','shuffle','native_perm','delta_perm','learn_perm'):
                    v = np.array(run['steps'][i][m])
                    assert v.shape==(16,24) and v.min()>=0 and v.max()<=3
                    check_output(v,score[m.split('_')[0]],m,n,blank)
                    if m=='native':
                        assert (v==now.argmax(2)).all()
                    good = y==v[:,:n]
                    bad = y!=now.argmax(2)[:,:n]
                    matched = int(good.sum())
                    paired = int((y[:,None,:]==v[None,:,:n]).sum())-matched
                    stats = dict(taught=matched,changed=int((v[:,n:]!=blank[:,n:]).sum()),
                        saved=int((good&bad).sum()),lost=int((~good&~bad).sum()),mismatch=paired)
                    key = f'{seed}/{kind}/{m}/'
                    if i==2:
                        same,right,both = 0,0,0
                        for j,q in enumerate(questions):
                            table = v[:,8*j:8*j+8]
                            same += int(sum(np.all(table==maps[j],axis=1)))
                            predicted = q(table)
                            assert predicted.tolist()==run['answers'][m][j]
                            hit = predicted==q(maps[j])
                            right += int(hit.sum())
                            both += int((hit[:,:32]&hit[:,32:]).sum())
                        stats.update(full=same,answers=right,pairs=both)
                        out[kind+'/'+m] = dict(**stats,damage=stats['changed']+rows[key+'0']['changed']+rows[key+'1']['changed'])
                    rows[key+str(i)] = stats
        summary[str(seed)] = out
        main,orig,diff,mix = [out['joint/'+method] for method in ('learn','native','delta','shuffle')]
        checks[str(seed)] = dict(full=main['full']>29,task=main['answers']>1945,
            intact=main['damage']<=orig['damage'],gain=main['taught']>max(orig['taught'],diff['taught'],mix['taught']),
            signal=main['taught']>main['mismatch']/15)
    assert read(root/'decisions.json.gz')==rows
    assert read(root/'score.json')==dict(groups=summary,checks=checks,keep=all(all(v.values()) for v in checks.values()))
    print('Rebuilt opposite-panel ridge fits, choices, assignments and test outcomes.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
