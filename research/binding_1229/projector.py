"""Question-dependent linear maps on the two fast-weight changes."""
from pathlib import Path
from time import perf_counter_ns as clock
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'holdout_1227'))
from holdout import Reader,rank,net,np,fingerprint
from scope import unit,SITES,OPTIONS,blind


def ratio(a,b):
    return np.divide(a,b,out=np.zeros_like(a),where=b>0)


def fit(h,c,basis):
    a=unit(h).T
    inv=np.linalg.pinv(a,rcond=1e-10)
    coef=c@basis.T
    weights=np.stack([(a*v)@inv for v in coef.T])
    err=0.
    for q in c:
        direct=(a*(c@q))@inv
        packed=np.einsum('k,kij->ij',basis@q,weights)
        err=max(err,float(abs(packed-direct).max()))
    assert err<1e-7
    return weights,dict(rank=int(np.linalg.matrix_rank(a,tol=1e-10)),compressionError=err,
                        norm=float(np.linalg.norm(weights)))


def read_maps(p,state,keys,queries,basis,maps):
    # Process each column separately. Queries in the same column need not agree.
    coeff=unit(p['tokens'][queries[:,:,2]])@basis.T
    fractions=[];energies=[];values=[]
    for k in SITES:
        a,b=(state[k+t].astype(float)-p[k+t] for t in ('F1','F2'))
        initial=np.square(a).sum((1,2));key=unit(keys[k])
        anchors=unit(p[k+'values'][list(OPTIONS)])
        task=[];match=[];scores=[]
        # Products shared only across queries of the same individual.
        ta=maps[k+'F1'][None]@a[:,None]
        tb=maps[k+'F2'][None]@b[:,None]
        for j in range(queries.shape[1]):
            coeffs=coeff[:,j]
            u=np.einsum('nd,ndij->nij',coeffs,ta)
            v=np.einsum('nd,ndij->nij',coeffs,tb)
            length=np.square(u).sum((1,2))
            task.append(ratio(length,initial))
            match.append(ratio(np.square(key[:,j:j+1]@u).sum((1,2)),length))
            scores.append(np.square(unit(v,(1,2))@anchors.T).sum(1))
        fractions.append(np.stack(task,axis=1))
        energies.append(np.stack(match,axis=1))
        values.append(np.stack(scores,axis=1))
    return np.stack(fractions,axis=-1),np.stack(energies,axis=-1),np.mean(values,axis=0)


class BoundReader(Reader):
    def __init__(self,*args):
        super().__init__(*args)
        start=clock();items=np.array(self.fit['inputs'])[:,None,:]
        keys=self.forward(blind(items),None)['keys']
        c=unit(self.p['tokens'][items[:,0,2]])
        _,s,v=np.linalg.svd(c,full_matrices=False)
        self.basis=v[s>s[0]*1e-10].copy()
        assert len(self.basis)==3
        self.ops={};info={}
        for k in SITES:
            a=keys[k][:,0]
            b=net.gelu(net.Tensor(a)@self.p[k+'F1']).v
            for t,h in [('F1',a),('F2',b)]:
                self.ops[k+t],info[k+t]=fit(h,c,self.basis)
        self.fit_ns=clock()-start
        self.projection=dict(fit=info,stamp=self.stamp(),
                     sharedBytes=self.basis.nbytes+sum(z.nbytes for z in self.ops.values()))
        self.ns=0

    def stamp(self):return fingerprint(dict(self.ops,basis=self.basis))

    def read(self,x,state,fake=1):
        r,keys=super().read(x,state,fake)
        start=clock()
        fraction,energy,value=read_maps(self.p,state,keys,x,self.basis,self.ops)
        ok=fraction.mean(-1)>.125
        assert all(np.isfinite(v).all() for v in (fraction,energy,value))
        r.update(baseEnergy=r['energy'],baseScope=r['scope'],baseValue=r['value'],fraction=fraction,
                 energy=np.where(ok[:,:,None],energy,0.),scope=ok.astype(float),value=value,localEnergy=energy)
        self.ns+=clock()-start
        return r,keys

    def check(self):
        super().check()
        assert self.stamp()==self.projection['stamp']
