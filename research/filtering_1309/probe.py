"""Run independent feedback paths. The selector never receives the error position."""
from itertools import combinations
from pathlib import Path
import sys
from train import read,save,np,fit_model,tree,prior,universe,recall,METHODS


def session(bank,test,oracle,method,positive,cache):
    live=np.arange(len(bank))
    mistakes=np.zeros(len(bank),dtype=int)
    code=mistakes.copy()
    history=[]
    for turn in range(12):
        if method=='silent' or len(live)<2:
            break
        key=live.tobytes()
        if key not in cache:
            yes=bank[live].sum(axis=0)
            split=np.minimum(yes,len(live)-yes)
            cache[key]=int(split.argmax()) if split.max()>0 else None
        addr=cache[key]
        if addr is None:
            break
        y=oracle(addr,turn+1)
        err=bank[:,addr]!=y
        code=2*code+err
        mistakes+=err
        if method=='rnn':
            live=np.flatnonzero(positive[turn][code])
        else:
            live=np.flatnonzero(mistakes<=int(method=='one'))
        history.append([addr,y,live.tolist()])
    return dict(log=history,now=recall(test,live))


def run(dest,seed,fit):
    params,trace=fit_model(int(seed))
    logits=tree(params,12)[2]
    positive=[z>=0 for z in logits]
    out={}
    old=prior(seed+'.json.gz')['rows']['14']
    for j,t in enumerate(fit):
        bank,test=universe(t,old[j]['mass'])
        p=t['visible']
        a,b=sorted(t['change'][:2])
        cache={}
        for k in ('clean','swap'):
            visible=p.copy()
            if k=='swap':
                visible[a],visible[b]=visible[b],visible[a]
            tab=dict(zip(t['codes'],t['values']))
            bits=[tab[sum(1<<v for i,v in enumerate(visible) if x>>i&1)] for x in t['questions']]
            answers=bits+[u^v for u,v in combinations(bits,2)]
            for fault in range(14):
                def oracle(addr,turn):
                    return answers[addr]^int(turn==fault or (fault==13 and turn<3))
                out[f'{j}/{k}/{fault}']={m:session(bank,test,oracle,m,positive,cache) for m in METHODS}
    save(dest,seed+'.json.gz',dict(trace=trace,logits=[z.tolist() for z in logits],rows=out))
    print('Learned filter and replayed',seed,trace)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
