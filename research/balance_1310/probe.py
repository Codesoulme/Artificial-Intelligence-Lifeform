"""Select separating questions by branch balance. Use one common frozen filter."""
from pathlib import Path
from itertools import combinations
import sys
from train import (read,save,np,ROOT,digest,recurrent,tree,prior,universe,recall,METHODS,
                   graph,compress,forward,items,fit_model,CASES)
from calibration_1306.probe import network


def ask(bank,live,can,method,used,remain):
    votes=bank[live]
    yes=votes.sum(axis=0)
    balance=np.minimum(yes,len(live)-yes)
    valid=balance>0
    if method=='unique':
        valid[list(used)]=False
    if not valid.any():
        return None
    if method in ('weighted','exact'):
        weights=np.where(can,remain-1,1)
        gap=abs(2*(weights@votes)-weights.sum())
        valid&=(gap==gap[valid].min())
    return int(np.where(valid,balance,-1).argmax())


def session(bank,test,oracle,method,positive):
    live=np.arange(len(bank))
    mistakes=np.zeros(len(bank),dtype=int)
    code=mistakes.copy()
    history=[]
    used=set()
    for turn in range(12):
        if len(live)<2:
            break
        can=mistakes[live]==0 if method=='exact' else positive[turn][2*code[live]+1]
        addr=ask(bank,live,can,method,used,12-turn)
        if addr is None:
            break
        used.add(addr)
        y=oracle(addr,turn+1)
        err=bank[:,addr]!=y
        code=2*code+err
        mistakes+=err
        live=np.flatnonzero(mistakes<=1 if method=='exact' else positive[turn][code])
        history.append([addr,y,live.tolist()])
    return dict(log=history,now=recall(test,live))


def run(dest,seed,fit):
    folder=ROOT.parent/'filtering_1309/results'
    name=seed+'.json.gz'
    assert digest(folder/name)==read(folder/'records.json')[name]
    frozen=read(folder/name)
    logits=tree(recurrent(int(seed))[0],12)[2]
    assert [z.tolist() for z in logits]==frozen['logits']
    positive=[z>=0 for z in logits]
    out={}
    old=prior(name)['rows']['14']
    network_weights=network(14,fit_model(int(seed))[0]['relative'])
    codes=items(14,2)+items(14,3)
    masses=[]
    for j,t in enumerate(fit):
        tab=dict(zip(t['codes'],t['values']))
        values=np.array([tab.get(x,-3) for x in codes])
        mass=(network_weights@np.column_stack([values==v for v in (0,1)])).tolist()
        masses.append(mass)
        if j<16:
            assert mass==old[j]['mass']
        bank,test=universe(t,mass)
        p=t['visible']
        a,b=sorted(t['change'][:2])
        for k in ('clean','swap'):
            visible=p.copy()
            if k=='swap':
                visible[a],visible[b]=visible[b],visible[a]
            bits=[tab[sum(1<<v for i,v in enumerate(visible) if x>>i&1)] for x in t['questions']]
            answers=bits+[u^v for u,v in combinations(bits,2)]
            for fault in range(14):
                def oracle(addr,turn):
                    return answers[addr]^int(turn==fault or (fault==13 and turn<3))
                key=f'{j}/{k}/{fault}'
                out[key]={m:session(bank,test,oracle,m,positive) for m in METHODS}
                if j<16:
                    assert out[key]['plain']==frozen['rows'][key]['rnn']
    save(dest,name,dict(masses=masses,rows=out))
    print('Replayed and rebalanced',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
