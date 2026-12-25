"""Post hoc, on the same questions. Separate old evidence from observations during a shift."""
import gzip, json, math, sys
from pathlib import Path
import numpy as np


def run(folder):
    def read(name):
        return json.loads(gzip.decompress((folder/(name+'.json.gz')).read_bytes()))
    events=read('events');weights=read('fit')['models']['dual']['weights']
    assert len(events)==128
    results={}
    ix=np.random.default_rng(11871).integers(0,128,(5000,128))
    for arm in ('stable','swap','return','partial','long','flat'):
        first=5 if arm=='long' else 8
        end=10 if arm=='long' else 11
        records=[]
        for seed,world in events.items():
            if (folder/'STOP').exists() or (Path(__file__).parent/'STOP').exists():raise SystemExit('STOP')
            rows=world[arm]['rows'];traces=world[arm]['traces']
            selection=traces['dual_choose'];fast=traces['full_replay'];slow=traces['slow_replay']
            histories=[[],[],[],[]]
            short=long=recent=0.
            out=[]
            for t,((pair,_,truth),step) in enumerate(zip(rows,selection,strict=True)):
                j,pause,y,p0,p1,alpha=step
                assert fast[t][0]==slow[t][0]==j and y==truth[j]
                other=1-j
                src=pair[other]
                f=fast[t][3+other]
                label=truth[other]
                def decision(items):
                    n=len(items)
                    b=(1+sum(z for _,z in items))/(2+n)
                    feat=[1,f-b,abs(f-b),abs(f-.5),abs(b-.5),n/(2+n),short,long,recent]
                    a=1/(1+math.exp(-sum(w*x for w,x in zip(weights,feat,strict=True))))
                    return a*f+(1-a)*b,a,b
                hist=histories[src]
                p,a,b=decision(hist)
                assert abs(b-slow[t][3+other])<1e-12 and abs(a-alpha)<1e-12
                assert abs(p-[p0,p1][other])<1e-12 and pause==int(p>.25)
                if t>=end:
                    # Only modify the slow input at this readout. Global errors remain factual.
                    strip,_,stripped_slow=decision([(i,z) for i,z in hist if i>=first])
                    clean=decision([(i,z) for i,z in hist if i<first or i>=end])[0]
                    bit=lambda x:int(x>.25)
                    cost=lambda x:.25 if bit(x) else label
                    out.append([cost(p),cost(f),cost(b),cost(strip),cost(clean),min(cost(f),cost(b)),
                        int(bit(f)!=bit(b)),int(bit(p)!=bit(f)),int(cost(p)<cost(f)),int(cost(p)>cost(f)),
                        int(bit(p)!=bit(strip)),int(bit(p)!=bit(clean)),1-a,int(any(i<first for i,_ in hist)),
                        int(any(first<=i<end for i,_ in hist)),int(cost(b)<cost(f)),int(cost(b)>cost(f)),
                        int(bit(b)==1 and bit(f)==0),int(bit(b)==0 and bit(f)==1),
                        int(bit(b)==1 and bit(f)==0 and label==1),int(bit(b)==0 and bit(f)==1 and label==0),
                        int(bit(b)==1 and bit(f)==0 and bit(p)==1),int(bit(b)==0 and bit(f)==1 and bit(p)==0),
                        int(bit(f)==0 and bit(b)==1 and len(hist)<2),int(bit(b)==0),
                        int(bit(b)==0 and label==1),int(bit(b)==1 and label==1),int(bit(b)!=bit(stripped_slow)),
                        int(bit(b)==0 and bit(stripped_slow)==1 and label==0),int(bit(b)==0 and bit(stripped_slow)==1 and label==1)])
                histories[pair[j]].append((t,y))
                recent=(slow[t][3+j]-y)**2-(fast[t][3+j]-y)**2
                short=.4*short+.6*recent
                long=.85*long+.15*recent
            records.append(out)
        arr=np.array(records)
        assert arr.shape==(128,16-end,30)
        names='dual fast slow strip_old strip_shift best disagree use_slow improved harmed old_flips shift_flips slow_mass old_visible shift_visible slow_wins slow_loses stop go stop_wins go_wins use_stop use_go sparse_stop slow_go slow_wrong slow_prevented slow_flips old_right old_wrong'.split()
        total=dict(zip(names,arr.sum((0,1)).tolist(),strict=True))
        assert total['use_slow']==total['improved']+total['harmed']
        assert total['disagree']==total['slow_wins']+total['slow_loses']
        assert total['use_slow']<=total['disagree']
        assert total['stop']+total['go']==total['disagree']
        assert total['stop_wins']+total['go_wins']==total['slow_wins']
        assert total['use_stop']+total['use_go']==total['use_slow']
        assert total['slow']==total['slow_wrong']+.25*(128*(16-end)-total['slow_go'])
        window=dict(n=arr.shape[0]*arr.shape[1],totals=total,paired={},steps=arr.sum(0).tolist(),fields=names)
        for i in range(1,6):
            diff=(arr[:,:,0]-arr[:,:,i]).sum(1)
            window['paired'][names[i]]=dict(delta=float(diff.sum()),per_world=diff.tolist(),
                                          ci=np.quantile(diff[ix].mean(1),[.025,.975]).tolist())
        results[arm]=window
        print(arm,total,flush=True)
    return results


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    root=Path(sys.argv[1]);data=run(root);path=root/'diagnose.json'
    if path.exists():assert json.loads(path.read_bytes())==data
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            json.dump(data,f,sort_keys=True,indent=2,allow_nan=False)
            f.write('\n')
