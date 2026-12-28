"""Change the tolerance and the timing of verification without teacher hints."""
from pathlib import Path
from math import comb
import sys
from train import read,save,np,teacher,universe,recall,prior,FAULTS


def stage(bank,oracle,cache,cap,budget,history=(),plain=False):
    log=list(history)
    errors=np.zeros(len(bank),dtype=int)
    for q,y in log:
        errors+=bank[:,q]!=y
    for remain in range(budget,0,-1):
        live=np.flatnonzero(errors<=cap)
        if len(live)<2:
            break
        key=cap,remain,plain,errors.clip(max=cap+1).tobytes()
        if key not in cache:
            votes=bank[live]
            yes=votes.sum(axis=0)
            smaller=np.minimum(yes,len(live)-yes)
            valid=smaller>0
            if not valid.any():
                cache[key]=None
            else:
                if not plain:
                    weight=np.array([comb(remain-1,cap-int(n)) for n in errors[live]])
                    gap=abs(2*(weight@votes)-weight.sum())
                    valid&=gap==gap[valid].min()
                cache[key]=int(np.where(valid,smaller,-1).argmax())
        q=cache[key]
        if q is None:
            break
        y=oracle(q,len(log)+1)
        log.append([q,y])
        errors+=bank[:,q]!=y
    return log


def finish(bank,test,log,method,n):
    errs=np.zeros(len(bank),dtype=int)
    result=[]
    split=min(n,10) if method=='reserve' else n
    cap=1 if method in ('plain','weighted') else 2
    for q,y in log:
        errs+=bank[:,q]!=y
        old=method in ('hold','reopen','reserve','extra') and len(result)<split
        result.append([q,y,np.flatnonzero(errs<=(1 if old else cap)).tolist()])
    live=np.flatnonzero(errs<=cap)
    now=recall(test,live)
    if method=='hold' and errs.min()>1:
        now=[-4]*len(now)
    record=dict(log=result,now=now)
    if method not in ('plain','weighted'):
        record['final']=live.tolist()
    return record


def run(dest,seed,fit):
    data=prior(seed+'.json.gz')
    out={}
    for j,t in enumerate(fit):
        bank,test=universe(t,data['masses'][j+16])
        cache={}
        for k in ('clean','swap'):
            bits=teacher(t if k=='swap' else dict(t,change=[0,0]))[0]
            for f,flips in FAULTS.items():
                def oracle(q,turn):
                    return bits[q]^int(turn in flips)
                def ask(cap,budget,history=(),plain=False):
                    return stage(bank,oracle,cache,cap,budget,history,plain)
                base=ask(1,12)
                paths=dict(plain=ask(1,12,plain=True),weighted=base,hold=base,reopen=base,
                           reserve=ask(2,2,base[:10]),extra=ask(2,2,base),two=ask(2,12),long=ask(2,16))
                group={m:finish(bank,test,log,m,len(base)) for m,log in paths.items()}
                if f in ('none','first','last','early'):
                    old={'none':0,'first':1,'last':12,'early':13}[f]
                    for m in ('plain','weighted'):
                        assert group[m]==data['rows'][f'{j+16}/{k}/{old}'][m]
                out[f'{j}/{k}/{f}']=group
    save(dest,seed+'.json.gz',out)
    print('Compared retention and verification',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
