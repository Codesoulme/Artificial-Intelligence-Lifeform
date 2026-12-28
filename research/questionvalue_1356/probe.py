"""Use matched menus and expose only selected replies to each policy."""
from pathlib import Path
import sys
from train import (read,save,SEEDS,np,ARMS,samples,learn,forward,scenes,pool,matrix,
                   policy,teacher,answer)


def episode(mode,net,p,initial,menus,tests,size,bank,ref):
    ids=initial.copy()
    hist=[bank[i] for i in ids]
    ys=[teacher(p,q) for q in hist]
    report=[]
    for menu in menus:
        if mode=='balance':
            keep=(ref[ids]==np.array(ys)[:,None]).all(0)
            gains=np.minimum(ref[menu][:,keep].sum(1),keep.sum()-ref[menu][:,keep].sum(1))
            k=int(gains.argmax())
            scores=gains.tolist()
        else:
            k,scores=policy(mode,[bank[i] for i in menu],hist,ys,size,net)
        i=menu[k]
        ids.append(i)
        hist.append(bank[i])
        ys.append(teacher(p,bank[i]))
        report.append(dict(chosen=k,scores=scores))
    return dict(ids=ids,ys=ys,report=report,**answer(hist,ys,size,tests))


def run(dest,seed,cfg):
    u=cfg['seeds'][SEEDS.index(int(seed))]
    x,y,gains=samples(u,cfg)
    nets={}
    metrics={}
    for m in ['learn','blind']:
        z=x.copy()
        if m=='blind':
            z[:,10:]=0
        nets[m]=learn(u,z,y,cfg['steps'])
        metrics[m]=float(np.mean((forward(nets[m],z)-y)**2))
    records={}
    for size in (3,5):
        bank=pool(size)
        ref=matrix(bank,size)
        records[str(size)]=[{m:episode(m,nets.get(m),p,init,menus,tests,size,bank,ref if m=='balance' else None)
                for m in ARMS} for p,init,menus,tests in scenes(u,cfg,size,False)]
    save(dest,seed+'.json.gz',dict(nets={k:[w.tolist() for w in v] for k,v in nets.items()},
                                    mse=metrics,gains=gains,records=records))
    print('Tested transferable question choices',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,path=sys.argv[1:]
    run(Path(dest),seed,read(Path(path)))