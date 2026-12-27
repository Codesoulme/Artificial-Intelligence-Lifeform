"""Single-write scope reconstruction from first and second fast-weight changes."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'energy_1222'
sys.path.insert(0,str(PREV))
import energy as old
from energy import np,net,prior,learn,fingerprint,blind,reset,cli,SITES,OPTIONS


def stop():
    old.stop()
    if any((p/'STOP').exists() for p in (HERE,HERE/'results',HERE/'evidence',PREV/'results')):
        raise SystemExit('STOP')


def unit(x,axis=-1):
    a=x.astype(float)
    length=np.sqrt(np.sum(a*a,axis=axis,keepdims=True))
    return np.divide(a,length,out=np.zeros_like(a),where=length>0)


def fit(keys,cues):
    k=unit(keys)
    _,s,b=np.linalg.svd(cues,full_matrices=False)
    basis=b[s>s[0]*1e-10]
    gram=(k@k.T)**2
    alpha,_,rank,_=np.linalg.lstsq(gram,cues@basis.T,rcond=1e-10)
    weights=np.einsum('ij,ia,ib->jab',alpha,k,k)
    assert np.isfinite(weights).all()
    return (weights,basis),int(rank)


def predict(moment,params):
    weights,basis=params
    return (moment.reshape(len(moment),-1)@weights.reshape(len(basis),-1).T)@basis


def summary(p,state,maps):
    tasks=[];values=[]
    for k in SITES:
        a,b=(unit(state[k+t].astype(float)-p[k+t],(1,2)) for t in ('F1','F2'))
        tasks.append(predict(a@a.transpose(0,2,1),maps[k]))
        anchors=unit(p[k+'values'][list(OPTIONS)])
        values.append(np.square(b@anchors.T).sum(1))
    return unit(np.mean(tasks,axis=0)),np.mean(values,axis=0)


def decide(x,p,state,maps,r):
    # No access to a teaching record, class, position oracle or task-id comparison.
    task,values=summary(p,state,maps)
    scope=(unit(p['tokens'][x[:,:,2]])*task[:,None]).sum(-1)
    scores=np.broadcast_to(values[:,None],(*scope.shape,4))
    candidate=scores.argmax(-1)
    written=scores.sum(-1)>0
    inactive=r['energy'].mean(-1)<=.5
    use=written&inactive&(scope>.5)
    def exclude(mask,y):
        z=np.where(np.arange(4)==y[:,:,None],-np.inf,r['before'])
        return np.where(mask,z.argmax(-1),r['forced'])
    return dict(scope=scope,value=scores,mask=np.where(use,candidate,-1),
                scoped=exclude(use,candidate),anyTask=exclude(written&inactive,candidate),
                shifted=exclude(use,(candidate+1)%4))


class Reader(old.Reader):
    def __init__(self,*args):
        stop()
        super().__init__(*args)
        x=np.array(self.fit['inputs'])[:,None,:]
        keys=self.forward(blind(x),None)['keys']
        target=unit(self.p['tokens'][x[:,0,2]])
        self.maps={};ranks={}
        for k in SITES:
            self.maps[k],ranks[k]=fit(keys[k][:,0],target)
        self.spec=dict(ranks=ranks,dimensions=[len(self.maps[k][1]) for k in SITES],
                       sharedBytes=sum(a.nbytes for pair in self.maps.values() for a in pair),
                       stamp=fingerprint({k+str(i):a for k,v in self.maps.items() for i,a in enumerate(v)}))

    def read(self,x,state,fake=1):
        stop()
        r,keys=super().read(x,state,fake)
        r.update(decide(x,self.p,state,self.maps,r))
        return r,keys
