"""Score physical answers, storage and abstention when a required name was never taught."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,read,save,digest,SEEDS,MAIN,MODES,scenario,answers,labels


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        doc = read(root/f'{seed}.json.gz')
        code = labels(seed)
        _,truth,roles,_,_,queries = scenario(seed)
        test = np.tile(roles[384:],(2,1,1))
        correct = answers(truth,test,queries)
        changing = correct[:32]!=correct[32:]
        base = np.argmax(doc['structured'],axis=-1)
        base_ok = answers(base,test,queries)==correct
        for name in MODES:
            record = doc[name]
            slots = np.asarray(record['slots'])
            valid = (slots>=0).all(2)
            positions = np.tile(np.maximum(slots[384:416],0),(2,1,1))
            memory = np.argmax(record['scores'],axis=-1)
            predicted = answers(memory,positions,queries)
            ok = np.tile(valid[384:416],(2,1)) & (predicted==correct)
            pair = ok[:32]&ok[32:]
            live,extra,size,complete = 0,0,0,0
            for i,registry in enumerate(record['tables']):
                indices = np.full((3,4),-1)
                for j,group in enumerate(registry):
                    size += sum(len(x.encode('utf8')) for x in group)
                    for index,key in enumerate(group):
                        if key in code[i][j][:4]:
                            indices[j,code[i][j].index(key)] = index
                            live += 1
                        else:
                            extra += 1
                for room in range(4):
                    if indices[0,room]<0 or np.any(indices[1:]<0):
                        continue
                    addr = np.r_[indices[2],4+indices[1]]
                    complete += int(np.array_equal(memory[i,indices[0,room],addr],truth[i,room]))
            rows[f'{seed}/{name}'] = dict(live=live,extra=extra,bytes=size,full=complete,
                teach=int(valid[:384].sum()),missing=int((~valid[384:416]).sum()),reject=int((~valid[416:]).sum()),
                both=int(ok.sum()),bothPairs=int(pair.sum()),changed=int(changing.sum()),
                bothChanged=int((pair&changing).sum()),controlPairs=int((base_ok[:32]&base_ok[32:]).sum()))
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        data = {m:rows[f'{seed}/{m}'] for m in MODES}
        groups[str(seed)] = data
        gates = {}
        for condition in ('clean','extra'):
            z = data[condition+'_'+MAIN]
            gates[condition] = (z['live']==192 and z['extra']==0 and z['teach']==6144 and z['full']>=60
                and z['missing']==0 and z['reject']==512 and z['bothPairs']>=490
                and z['bothPairs']>=max(z['controlPairs'],data[condition+'_known']['bothPairs'])-10
                and z['bothPairs']>max(data[condition+'_'+k]['bothPairs'] for k in ('rotate','shuffle')))
        gates['interference'] = data['extra_chosen']['bothPairs']>data['extra_all']['bothPairs']
        checks[str(seed)] = gates
    return dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    model=read((Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')/'fit.json')
    rows=evaluate(model,Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')
    doc=score(rows,model)
    duration=time.perf_counter_ns()-start
    if len(sys.argv)==1:
        root=ROOT/'results'
        assert rows==read(root/'decisions.json.gz') and doc==read(root/'score.json')
        assert all(digest(root/k)==v for k,v in read(root/'records.json').items())
    else:
        root=Path(sys.argv[1])
        save(root,'decisions.json.gz',rows)
        save(root,'score.json',doc)
        save(root,'score-time.json',dict(ns=duration))
    print('Scored transfer',doc['keep'])
