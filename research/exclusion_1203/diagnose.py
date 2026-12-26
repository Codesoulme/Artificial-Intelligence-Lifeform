"""Reproduce the unmodified first batch and separate all terms in the failed preflight."""
from pathlib import Path
import sys
import numpy as np
from fit import prior,stop,fast190,forward,fingerprint,old,gradient_check,net,schedule,SEEDS


def diagnose(seed):
    stop();first=schedule(seed)[0];p,_=prior.train(seed);before=fingerprint(p)
    n=old(p)[1];err=gradient_check(net);pos,neg,prev=first
    y,z=neg[2:];others=[z]+[k for k in range(4) if k not in (y,z)]
    refs={};rows=[];info=None
    for k in others:
        gradients={};losses={}
        for method in ('full','exclude'):
            step=(pos,(*neg[:3],k),prev)
            out=forward(p,step,method)
            facts=dict(prediction=out['scores'].tolist(),state=fingerprint(out['state']),
                       aux={key:v for key,v in out['details'].items() if key!='task'})
            if info is None:info=facts
            assert facts==info
            gradients[method]=np.concatenate([v.ravel() for _,v in sorted(out['grad'].items())]).astype(np.float64)
            losses[method]=out['loss'];del out
        full,exc=gradients.values()
        if not refs:refs=dict(full=full,exclude=exc,loss=losses['exclude'])
        assert exc.tobytes()==refs['exclude'].tobytes() and losses['exclude']==refs['loss']
        diff=float(np.linalg.norm(full-exc)/np.linalg.norm(full))
        shift=float(np.linalg.norm(full-refs['full'])/np.linalg.norm(refs['full']))
        rows.append(dict(z=k,loss=losses,shift=shift,diff=diff,norm=float(np.linalg.norm(full))))
    scores=np.array(info['prediction'])[1,1];prob=np.exp(scores-scores.max());prob/=prob.sum()
    assert fingerprint(p)==before
    return dict(seed=seed,first=first,old=n,unchanged=True,sameExclusion=True,initial=before,
                derivatives=err,byLabel=rows,prob=prob.tolist(),passed=rows[0]['diff']>1e-4 and rows[1]['shift']>1e-4,**info)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    fast190.enable();dest=Path(sys.argv[1]);seed=int(sys.argv[2]);assert seed in SEEDS
    data=diagnose(seed);dest.mkdir(parents=True,exist_ok=False);prior.dump(dest/'diagnosis.json',data)
    print(seed,data['passed'],data['byLabel'],data['prob'],flush=True)
