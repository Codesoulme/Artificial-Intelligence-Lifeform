"""Write the fourth fast matrix, then use only the normal four output scores."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from rankwrite_1400.train import read,save,MODES,ORDER,task,answer
from response_1267.probe import Reader,check,net,reset,np,fingerprint
from scope import blind,OPTIONS
from cycle_1268.stream import layout

SITE = 'm4.F2'


def prepare(model,refs):
    # Reconstruct the untouched terminal activation and gate. The last RMS divisor is positive.
    tokens = refs[None]
    batch = blind(tokens)
    initial = model.forward(batch,None)
    p = {k:net.Tensor(v) for k,v in model.p.items()}
    s = len(refs)
    x = p['tokens'][refs]+p['position'][:3]
    for layer in range(1,5):
        x = net.block(x,p,layer)
        if layer in (2,4):
            x,_,_,_,gate = net.memory(x,p,layer,1,s,np.full(s,2),batch[1].astype(x.v.dtype),
                batch[2],batch[3].astype(x.v.dtype),None,'off',None,check)
    decoder = (model.p['tokens'][list(OPTIONS)]*model.p['final']).astype(float).T
    raw = x.v[:,2].astype(float)@decoder
    scale = np.sqrt((x.v[:,2].astype(float)**2).mean(1,keepdims=True)+1.e-5)
    gap = float(abs(initial['scores'][0]-raw/scale).max())
    assert gap<1.e-4
    h = net.gelu(net.Tensor(initial['keys']['m4.'][0])@p['m4.F1']).v.astype(float)
    rows = h*gate.v[:,2].reshape(s,1)
    output = (model.p['m4.out']+model.u['m4']).astype(float)@decoder
    assert np.isfinite(rows).all() and np.isfinite(output).all()
    stats = dict(rank=int(np.linalg.matrix_rank(rows)),output_rank=int(np.linalg.matrix_rank(output)),
        baseline_gap=gap,spectrum=np.linalg.svd(rows,compute_uv=False).tolist())
    return rows,output,raw,stats


def measure(model,refs,state):
    check()
    stamp = fingerprint(state)
    def call(query):
        scores = []
        for start in range(0,16,4):
            subset = {k:v[start:start+4] for k,v in state.items()}
            x = np.tile(query,(4,1,1))
            result = model.forward(blind(x),subset)
            assert all(np.array_equal(v,result['state'][k]) for k,v in subset.items())
            scores.append(result['scores'])
        return np.concatenate(scores)
    direct = call(refs)
    reverse = call(refs[::-1])[:,::-1]
    assert fingerprint(state)==stamp and np.isfinite(direct).all() and np.isfinite(reverse).all()
    return dict(scores=direct.tolist(),reversed=reverse.argmax(2).tolist(),
                gap=float(abs(direct-reverse).max()),stamp=stamp)


def multipliers(gram,rhs):
    # Active set for max rhs @ u - (u @ gram @ u)/2 over u >= 0.
    active = np.zeros(len(rhs),bool)
    u = np.zeros(len(rhs))
    for iteration in range(500):
        residual = rhs-gram@u
        residual[active] = -np.inf
        if residual.max()<1.e-9:
            break
        active[residual.argmax()] = True
        while active.any():
            z = np.zeros_like(u)
            z[active] = np.linalg.solve(gram[np.ix_(active,active)],rhs[active])
            negative = active&(z<=0)
            if not negative.any():
                u = z
                break
            ratio = u[negative]/np.maximum(u[negative]-z[negative],1.e-30)
            u += float(ratio.min())*(z-u)
            leave = np.flatnonzero(negative)[ratio.argmin()]
            active[leave] = False
            u[leave] = 0
            np.maximum(u,0,out=u)
    assert np.isfinite(u).all() and min(u)>=0
    return u,iteration+1


def solve(rows,output,raw,ids,labels,norm):
    indices = np.repeat(ids,3)
    best = labels[indices]
    other = (best+np.tile([1,2,3],len(ids)))%4
    b = raw[indices,other]-raw[indices,best]
    h = rows[indices]
    v = (output[:,best]-output[:,other]).T
    size = np.linalg.norm(h,axis=1)*np.linalg.norm(v,axis=1)
    gram = (h@h.T)*(v@v.T)/np.outer(size,size)
    def witness(gap):
        u,steps = multipliers(gram,(b+gap)/size)
        w = u/size
        delta = (h.T*w)@v
        length = np.linalg.norm(delta)
        bound = float(w@(b+gap)/(max(length,1.e-30)*norm))
        return delta,dict(weights=w.tolist(),bound=bound,steps=steps)
    _,minimum = witness(0.)
    edit,margin = witness(.05)
    single = float(max(0.,max(b/size))/norm)
    return edit,dict(single=single,zero=minimum,margin=margin)


def apply(model,state,side,targets,mode,rows,output,raw):
    base = model.p[SITE].astype(float)
    size = np.linalg.norm(base)
    ids = np.arange(8)+8*side if mode=='free' else np.arange(24)
    diagnostics,relative,residual = [],[],[]
    for i,y in enumerate(targets):
        check()
        edit,info = solve(rows,output,raw,ids,y,size)
        diagnostics.append(info)
        if mode=='bounded':
            edit *= min(1.,size/max(1.e-30,np.linalg.norm(edit)))
        state[SITE][i] = base+edit
        stored = state[SITE][i].astype(float)-base
        logits = raw+rows@stored@output
        margins = logits[ids,y[ids],None]-logits[ids]
        margins[np.arange(len(ids)),y[ids]] = np.inf
        residual.append(float(max(0.,.05-margins.min())))
        relative.append(float(np.linalg.norm(stored)/size))
    assert np.isfinite(relative+residual).all()
    return dict(relative=relative,residual=residual,certificates=diagnostics)


def run(dest,base,gate,seed,trained,fit):
    check()
    model = Reader(base,gate,seed,'cue',trained)
    mark = fingerprint(model.p)
    inputs = layout(0)+layout(1)
    extra = [list(v) for v in model.fit['inputs'] if list(v) not in inputs][:8]
    refs = np.array(inputs+extra)
    assert refs.shape==(24,3) and len(set(map(tuple,refs)))==24
    rows,output,raw,stats = prepare(model,refs)
    stats.update(row_gram=(rows@rows.T).tolist(),column_gram=(output.T@output).tolist(),
                 base_norm=float(np.linalg.norm(model.p[SITE].astype(float))),raw=raw.tolist())
    state = net.start(model.p,16)
    size = sum(v.nbytes for v in state.values())//16
    try:
        initial = measure(model,refs,state)
    finally:
        reset(state)
    results = {}
    for mode in MODES:
        state = net.start(model.p,16)
        static = {k:fingerprint({k:v}) for k,v in state.items() if k!=SITE}
        history = []
        replay = np.asarray(initial['scores']).argmax(2)
        try:
            for step,side in enumerate(ORDER):
                target = np.asarray(fit['targets'][str(seed)][step])
                before = fingerprint(state)
                replay[:,8*side:8*side+8] = target
                changes = apply(model,state,side,replay,mode,rows,output,raw)
                del target
                evidence = measure(model,refs,state)
                history.append(dict(before=before,**changes,**evidence))
            assert all(fingerprint({k:state[k]})==v for k,v in static.items())
            selected = np.array(history[-1]['scores']).argmax(2)
            predictions = [answer(task(seed,j),selected[:,8*j:8*j+8]).tolist() for j in (0,1)]
            branch = {k:v.copy() for k,v in state.items()}
            try:
                branch[SITE][...] = model.p[SITE]
                erased = measure(model,refs,branch)
            finally:
                reset(branch)
            assert not any(v.any() for v in branch.values())
            assert fingerprint(state)==history[-1]['stamp']
            results[mode] = dict(history=history,erased=erased,answers=predictions)
        finally:
            reset(state)
        assert not any(v.any() for v in state.values())
    model.check()
    assert fingerprint(model.p)==mark
    save(dest,str(seed)+'.json.gz',dict(seed=seed,refs=refs.tolist(),bytes=size,weights=mark,
         stats=stats,initial=initial,results=results))
    print('Read fourth-layer writes through original scores',seed)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest, base, gate, seed, trained, fit = sys.argv[1:]
    run(Path(dest), Path(base), Path(gate), int(seed), Path(trained), read(Path(fit)))
