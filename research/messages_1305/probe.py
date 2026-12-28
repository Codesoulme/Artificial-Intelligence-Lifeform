"""Read full and damaged support sets and intervene on the graph layout."""
from pathlib import Path
import sys
from train import read,save,np,MODELS,MAIN,fit_model,graph,compress,forward,matrix


def neural(q,p,codes,params):
    result={}
    for k in MODELS:
        f,z=compress(graph(q,p,codes,k),k)
        logits,_=forward(f,z,params[k])
        result[k]=(1/(1+np.exp(-logits))).reshape(len(q),len(codes))
    return result


def run(dest,seed,fit):
    models,trace=fit_model(int(seed))
    out={}
    for width,seq in fit.items():
        w=int(width)
        for j,t in enumerate(seq):
            codes=t['codes']
            q=t['order'][0]
            for f,p in enumerate(t['maps']):
                probs=neural(q,p,codes,models)
                def reverse(x):
                    return int(format(x,'0'+str(w)+'b')[::-1],2)
                flipped=neural(list(map(reverse,q[::-1])),[w-1-i for i in p[::-1]],
                               list(map(reverse,codes[::-1])),models)
                extra=neural([x+(1<<w) for x in q],p+[w],[x+(1<<w) for x in codes],models)
                gaps={k:[float(abs(flipped[k][::-1,::-1]-probs[k]).max()),
                         float(abs(extra[k]-probs[k]).max())] for k in MODELS}
                z=matrix(q,p,codes)['degree']
                a,b=models['degree']
                probs['degree']=1/(1+np.exp(-(np.tanh(z@a[:-1]+a[-1])@b[:-1]+b[-1])))
                table=models['table']
                probs['table']=np.array([table.get(tuple(v),0.) for v in z.reshape(-1,6)]).reshape(len(q),len(codes))
                mass={}
                for tag in ('mem','mixed'):
                    groups=np.array([[int(v==y) for y in (0,1)] for v in t[tag]])
                    mass[tag]={m:(z@groups).tolist() for m,z in probs.items()}
                out[f'{w}/{j}/{f}']=dict(mass=mass,gaps=gaps)
    save(dest,seed+'.json.gz',dict(trace=trace,rows=out))
    print('Evaluated graph messages',seed,trace)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
