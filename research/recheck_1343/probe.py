"""Seal policy parameters and question order from historical outcomes alone."""
from pathlib import Path
import sys
from train import (read,save,fit_model,histories,probabilities,rank,witness,
                   fingerprint)


def run(dest,seed,fit):
    for k in fit['widths']:
        witness(k)
    model=fit_model(int(seed))
    records={}
    for u,k in zip(fit['seeds'],fit['widths']):
        h,_,_=histories(u,fit['count'])
        p=probabilities(h,model['theta'])
        order=rank(p,k,model)
        assert rank(p[:,[0,2,1]],k,model)['learned']==order['learned']
        records[str(k)]=dict(order=order,history=fingerprint(dict(p=p.tolist())))
    save(dest,seed+'.json.gz',dict(model=model,checksum=fingerprint(model),records=records))
    print('Sealed transfer policy',seed,model['n'],model['repairs'],model['damage'])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
