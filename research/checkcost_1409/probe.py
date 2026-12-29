"""Stop on the first eligible item. Only the separate retrospective bound may inspect gold answers."""
from pathlib import Path
import sys
import numpy as np
from train import read,save,inputs,blocks,risks,loss,BRANCHES


def select(values,thresholds):
    result = []
    for row in values:
        for i,v in enumerate(row):
            if v>=thresholds[i] or i==15:
                result.append(i)
                break
    return result


def run(dest,seed,fit):
    config = fit[str(seed)]
    assert config['source']!=seed
    random = np.random.default_rng(29000000+seed).integers(16,size=384).tolist()
    logs = {}
    for branch in BRANCHES:
        fast,slow,hist,y = inputs(seed,branch)
        risk = risks(fast,slow,hist,np.array(config['w']))
        low = blocks(1-fast.max(2))
        defer = blocks((fast.max(2)<.8).astype(float))
        choices = dict(risk=select(risk,config['risk']),uncertain=select(low,config['uncertain']),
            random=random,first=select(defer,[1.]*16))
        cost = blocks(loss(fast,y))
        choices['oracle'] = cost.argmax(1).tolist()
        selected = {k:cost[np.arange(384),v].tolist() for k,v in choices.items()}
        logs[branch] = dict(choices=choices,saved=selected,risk=risk.tolist())
    for k in ('risk','uncertain','random','first'):
        assert logs['change']['choices'][k][:96]==logs['mislead']['choices'][k][:96]
    save(dest,str(seed)+'.json.gz',logs)
    print('Selected online checks on frozen predictions',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,unused1,unused2,seed,unused3,fit = sys.argv[1:]
    run(Path(dest),int(seed),read(Path(fit)))
