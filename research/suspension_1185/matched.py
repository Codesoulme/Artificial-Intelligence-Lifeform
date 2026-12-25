"""Post hoc action replay. Hold the selected sources and their labels fixed, vary only the pause rule."""
import gzip, math, json, sys
import numpy as np
from pathlib import Path


def replay(rows, trace, weights, mode):
    h=[0.]*4
    out=[]
    for t, ((pair,_,truth), (j,paused,y,p0,p1)) in enumerate(zip(rows,trace,strict=True)):
        a,b,c,d,e,f,u,v=weights
        k=pair[1-j]
        prob=1/(1+math.exp(-(u*h[k]+v)))
        if mode=='joint':
            assert abs(prob-[p0,p1][1-j])<1e-12 and (prob>.25)==paused
        assert y==truth[j]
        label=truth[1-j]
        pause=int(prob>.25)
        out.append([int(not pause)*label,pause,pause*(1-label),int(not pause)*(1-label),
                    label,(prob-label)**2])
        for i in range(4):
            if i==pair[j]:h[i]=math.tanh(a*h[i]+b*(2*y-1)+c)
            elif mode=='joint':h[i]=math.tanh(d*h[i]+e*(2*y-1)+f)
            elif mode=='decay':h[i]=math.tanh(d*h[i]+f)
    return out


def calculate(folder):
    def load(name):
        return json.loads(gzip.decompress((folder/(name+'.json.gz')).read_bytes()))
    log=load('events'); fit=load('fit')['models']
    report={}
    indices=np.random.default_rng(11850).integers(0,len(log),(5000,len(log)))
    for arm in ('stable','swap','partial','flat'):
        report[arm]={}
        for mode in ('joint','local','frozen_peer','decay'):
            weights=fit['local' if mode=='local' else 'joint']['weights']
            table=[]
            for k,world in log.items():
                if (folder/'STOP').exists() or (Path(__file__).parent/'STOP').exists():raise SystemExit('STOP')
                entry=world[arm]
                table.append(replay(entry['rows'],entry['traces']['joint_choose'],weights,mode))
            result=[]
            for t in range(16):
                values=[sum(col) for col in zip(*(row[t] for row in table))]
                wrong,pause,false_pause,correct,miss,brier=values
                assert wrong+pause+correct==len(table) and miss==wrong+pause-false_pause
                result.append(dict(wrong=wrong,pause=pause,false_pause=false_pause,correct=correct,
                                   missed=miss,brier=brier,cost=wrong+.25*pause))
            arr=np.array(table)
            costs=arr[:,:,0]+.25*arr[:,:,1]
            if mode=='joint':reference=costs
            windows={}
            for name,start,end in [('all',0,16),('early',0,8),('late',8,16)]:
                differences=(reference-costs)[:,start:end].sum(1)
                windows[name]=dict(total=float(costs[:,start:end].sum()),delta=float(differences.sum()),
                    ci=np.quantile(differences[indices].mean(1),[.025,.975]).tolist())
            report[arm][mode]=dict(steps=result,windows=windows)
    return report


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    root=Path(sys.argv[1])
    data=calculate(root)
    path=root/'matched.json'
    if path.exists():assert json.loads(path.read_bytes())==data
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            json.dump(data,f,sort_keys=True,indent=2,allow_nan=False)
            f.write('\n')
    for arm,by in data.items():
        print(arm,{m:seq['windows']['all']['total'] for m,seq in by.items()})
