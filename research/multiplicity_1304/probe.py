"""No enumeration in the candidate. Source probabilities are pooled only over unambiguous records."""
from pathlib import Path
import sys
from train import np,read,save,fit_model,matrix,objects,MODELS


def predict(x,weights):
    a,b=weights
    h=np.tanh(x@a[:-1]+a[-1])
    return 1/(1+np.exp(-(h@b[:-1]+b[-1])))


def run(dest,seed,fit):
    models,trace=fit_model(int(seed))
    out={}
    for w,tasks in fit.items():
        codes=objects(int(w))
        for j,t in enumerate(tasks):
            for f,p in enumerate(t['maps']):
                x=t['order'][0]
                mats=matrix(x,p,codes)
                probs={k:predict(mats[k],models[k]) for k in MODELS}
                lookup=models['table']
                values=np.array([lookup.get(tuple(v),-1) for v in mats['degree'].reshape(-1,6)]).reshape(len(x),len(codes))
                probs['table']=np.maximum(values,0.)
                mass={}
                for tag in ('mem','mixed'):
                    groups=np.array([[int(v==y) for y in (0,1)] for v in t[tag]])
                    mass[tag]={m:(z@groups).tolist() for m,z in probs.items()}
                out[f'{w}/{j}/{f}']=dict(mass=mass,unknown=int((values<0).sum()))
    save(dest,seed+'.json.gz',dict(trace=trace,rows=out))
    print('Learned relevance',seed,trace)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
