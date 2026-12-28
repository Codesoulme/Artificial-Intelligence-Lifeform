"""Fit only the two answers released to each branch."""
import numpy as np
from selector_1289.train import examples,features


def fit_pairs(data,answered):
    # Each answer is an address. Infer the signed action using the
    # locally extracted two possible address assignments.
    rows=examples()+[(data[i]['span'],'停止',data[i]['options'].index(a)) for i,a in answered]
    vectors=[features(s,k,False) for s,k,_ in rows]
    keys=sorted(set().union(*vectors))
    x=np.array([[v[k] for k in keys] for v in vectors],float)
    y=np.array([2*z-1 for _,_,z in rows])
    w=x.T@np.linalg.solve(x@x.T+np.eye(len(x)),y)
    coeff=dict(zip(keys,w.tolist()))
    return [sum(v*coeff.get(k,0.) for k,v in features(r['span'],'停止',False).items()) for r in data]


def policy(arm,data,answered,threshold):
    responses=dict(answered)
    scores=fit_pairs(data,answered) if arm in ('margin','conflict','random','risk') else [r['raw'] for r in data]
    return [None if arm=='defer' and abs(v)<=threshold else
            data[i]['options'].index(responses[i]) if i in responses else int(v>0)
            for i,v in enumerate(scores)]
