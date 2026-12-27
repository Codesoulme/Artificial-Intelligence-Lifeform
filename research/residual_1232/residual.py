"""T1232 from T1231. Blind side measurements at the final read."""
import sys,json,random
from itertools import permutations
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'span_1230'))
from span import Reader as Original,run_batch,cli,prior,guard



from time import perf_counter_ns as clock
from span import net,unit,np,SITES,fingerprint
from scope import blind,OPTIONS
from pool import mixture


class Reader(Original):
    def __init__(self,*args):
        super().__init__(*args)
        start=clock()
        x=np.array(self.fit['inputs'])[:,None,:]
        keys=self.forward(blind(x),None)['keys']
        self.keygap=0.;keys=self.precise_keys(x,keys)
        self.maps32={};ranks={};errors={}
        for k in SITES:
            h=unit(net.gelu(net.Tensor(keys[k][:,0].astype(float))@self.p[k+'F1'].astype(float)).v)
            gram=h.T@h
            w=np.linalg.pinv(gram,rcond=1e-10)
            err=float(abs(gram@w@gram-gram).max())
            assert err<1e-6 and np.isfinite(w).all()
            ranks[k]=int(np.linalg.matrix_rank(gram,tol=np.linalg.norm(gram,2)*1e-10))
            self.maps32[k]=w;errors[k]=err
        self.extra=dict(stamp=fingerprint(self.maps32),ranks=ranks,errors=errors,
                        sharedBytes=sum(x.nbytes for x in self.maps32.values()))
        self.setup32=clock()-start;self.ns32=0;self.last=None;self.gap32=0.

    def precise_keys(self,x,ref):
        # Same T1217 learned key function in float64. Verify against both native layers.
        p={k:net.Tensor(self.p[k].astype(float)) for k in ('tokens','position')}
        mixed,_=mixture(p,x,net.Tensor(self.w.astype(float)),self.arm)
        cue=net.norm(p['tokens'][x.reshape(-1,3)[:,2]])
        result={}
        for k in SITES:
            q=net.direction((mixed*cue)@self.p[k+'q'].astype(float))*1.6
            result[k]=q.v.reshape(ref[k].shape)
            self.keygap=max(self.keygap,float(abs(result[k]-ref[k]).max()))
        assert self.keygap<=1e-6,self.keygap
        return result

    def decode(self,keys,state):
        scores={m:[] for m in ('direct','whiten','full')}
        for k in SITES:
            q=net.Tensor(keys[k].astype(float))
            h=net.gelu(q@self.p[k+'F1'].astype(float)).v.astype(float)
            after=net.gelu(q@net.Tensor(state[k+'F1'].astype(float))).v.astype(float)
            v=unit(self.p[k+'values'][list(OPTIONS)])
            d=state[k+'F2'].astype(float)-self.p[k+'F2']
            for m,z in [('direct',h@d),('whiten',(h@self.maps32[k])@d),
                        ('full',after@state[k+'F2']-h@self.p[k+'F2'])]:
                y=unit(z)@v.T
                assert np.isfinite(y).all() and abs(y).max()<=1+1e-10
                scores[m].append(y)
        return {m:np.stack(z,axis=2) for m,z in scores.items()}

    def read(self,x,state,fake=1):
        r,keys=super().read(x,state,fake)
        if x.shape[1]==24:
            start=clock();out=self.decode(self.precise_keys(x,keys),state);self.ns32+=clock()-start
            if fake==1:
                assert self.last is None
                self.last=out
            else:
                for k,z in out.items():
                    gap=float(abs(z[:,::-1]-self.last[k]).max())
                    self.gap32=max(gap,self.gap32);assert gap<=1e-6,(k,gap)
        return r,keys

    def check(self):
        super().check()
        assert self.extra['stamp']==fingerprint(self.maps32) and self.last is None


def pairs():
    a=list(permutations(range(4),3));b=a.copy();rng=random.Random(123100)
    for _ in range(1000):
        rng.shuffle(b)
        if all(y!=x and y!=tuple((v+1)%4 for v in x) for x,y in zip(a,b)):return list(zip(a,b))
    raise AssertionError('no matching permutation')


def run(dest,base,gate,seed,arm,trained,cue,part):
    guard();assert arm=='cue'
    if (HERE/'STOP').exists():raise SystemExit('STOP')
    m=Reader(base,gate,seed,arm,trained);m.check_span=part==-1
    anchors=json.loads((HERE.parent/'ambiguity_1224/results/anchors.json').read_bytes())
    targets=[[17,24,c] for c in (34,35)]
    refs=[{r['y']:r for r in anchors if r['seed']==seed and r['query']==q} for q in targets]
    items=[[v,24,34] for v in (19,16,18)]+[[17,v,35] for v in (26,25,27)]
    assert all(r['source']==items[i*3] for i,d in enumerate(refs) for r in d.values())
    tests=[*targets,*items,*prior.OLD]
    start=max(0,part);cases=pairs()[start:start+8]
    batches=[];times=[]
    for mode in (('disabled','unique') if part==-1 else ('unique','duplicate','replay')):
        guard()
        if (HERE/'STOP').exists():raise SystemExit('STOP')
        seq=[0,1,0 if mode=='replay' else 2]
        order=[3*((i+cue)%2)+seq[i//2] for i in range(6)]
        def train(x):return (x[0],x[1],x[0]) if mode=='duplicate' else x
        labels=[train(a)+train(b) for a,b in cases]
        batch,timing=run_batch(m,refs,items,tests,order,labels,mode!='disabled',part==-1)
        for i,row in enumerate(batch['rows']):
            row['scores32']={k:v[i].tolist() for k,v in m.last.items()}
        if mode=='disabled':assert all(not np.any(z) for z in m.last.values())
        m.last=None
        batches.append(dict(**batch,mode=mode,order=order));times.append(timing)
    m.check();guard();dest.mkdir()
    doc=dict(keygap=m.keygap,extra=m.extra,gap32=m.gap32,seed=seed,cue=cue,part=part,tests=tests,items=items,identity=m.meta,spec=m.spec,
             projection=m.projection,batches=batches,pinvGap=m.max_diff)
    prior.dump(dest/'trace.json.gz',doc)
    prior.dump(dest/'time.json',dict(setup32=m.setup32,ns32=m.ns32,batches=times,fit=m.fit_ns,projection=m.ns,span=m.span_ns))
    print('completed',seed,cue,part,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=cli();p.add_argument('cue',type=int,choices=(34,35));p.add_argument('part',type=int,choices=(-1,0,8,16))
    run(**vars(p.parse_args()))
