"""Causal controller. Keep asked texts but obtain their answers from the fast readout."""
import numpy as np
from selector_1289.train import examples,features,predict,learn


def refit(asked,bits):
    rows=examples()+[(r['span'],r['stem'],v) for r,v in zip(asked,bits)]
    vectors=[features(s,k,False) for s,k,_ in rows]
    keys=sorted(set().union(*vectors))
    x=np.array([[v[k] for k in keys] for v in vectors],float)
    y=np.array([2*z-1 for _,_,z in rows])
    w=x.T@np.linalg.solve(x@x.T+np.eye(len(x)),y)
    return dict(weights=dict(zip(keys,w.tolist())))


def similar(row,other):
    a,b=[features(r['span'],r['stem'],False) for r in (row,other)]
    dot=lambda u,v:sum(n*v[k] for k,n in u.items())
    return dot(a,b)**2>=0.49*dot(a,a)*dot(b,b)


class Controller:
    def __init__(self,arm,threshold,schedule=()):
        self.arm=arm
        self.threshold=threshold
        self.schedule=schedule
        self.memory=[]
        self.base=learn(False)
        self.model=self.base
        self.bits=()

    def evaluate(self,row,readout):
        bits=tuple(int(v)^int(self.arm=='inverted') for v in readout[:len(self.memory)])
        assert all(v in (0,1) for v in bits)
        if bits!=self.bits:
            self.model=refit(self.memory,bits) if self.arm!='exact' else self.base
            self.bits=bits
        for old,v in zip(self.memory,bits):
            if row['span']==old['span'] and row['stem']==old['stem']:
                return float(2*v-1)
        return predict(self.model,row['span'],row['stem'],False)

    def ask(self,t,row,readout):
        left=2-len(self.memory)
        if t>=14 or not left or self.arm in ('frozen','oracle'):
            return False
        if self.arm in ('batch','random'):
            return t in self.schedule
        if 14-t==left:
            return True
        if self.arm=='early':
            return row['margin']<=self.threshold
        return (abs(self.evaluate(row,readout))<=self.threshold+1e-10 and
                not any(similar(row,old) for old in self.memory))
