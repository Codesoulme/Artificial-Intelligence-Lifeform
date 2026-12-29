"""Write the fourth fast matrix, then use only the normal four output scores."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from directfour_1399.train import read,save,MODES,ORDER,task,answer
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


def apply(model,state,side,targets,mode,rows,output,raw):
    focus = np.arange(8)+8*side
    ids = focus if mode=='free' else np.arange(16 if mode=='paired' else 24)
    current = state[SITE]
    base = model.p[SITE].astype(float)
    diff = current.astype(float)-base
    # A centered boost keeps all logit differences of non-target classes unchanged.
    center = np.eye(4)[targets]-.25
    ref = raw[focus]
    boost = ref.max(1)[None,:]+.05-ref[np.arange(8),targets]
    desired = center*boost[:,:,None]
    delta = desired-rows[focus]@diff@output
    constraints = np.zeros((16,len(ids),4))
    constraints[:,np.arange(8) if mode=='free' else focus] = delta
    shift = np.linalg.pinv(rows[ids],rcond=1.e-10)@constraints@np.linalg.pinv(output,rcond=1.e-10)
    updated = diff+shift
    ratio = np.linalg.norm(updated,axis=(1,2))/np.linalg.norm(base)
    if mode=='capped':
        updated *= np.minimum(1.,.1/np.maximum(1.e-12,ratio))[:,None,None]
    current[...] = base+updated
    actual = current.astype(float)-base
    error = rows[ids]@(actual-diff)@output-constraints
    assert np.isfinite(actual).all()
    return dict(relative=(np.linalg.norm(actual,axis=(1,2))/np.linalg.norm(base)).tolist(),
                residual=abs(error).max((1,2)).tolist())


def run(dest,base,gate,seed,trained,fit):
    check()
    model = Reader(base,gate,seed,'cue',trained)
    mark = fingerprint(model.p)
    inputs = layout(0)+layout(1)
    extra = [list(v) for v in model.fit['inputs'] if list(v) not in inputs][:8]
    refs = np.array(inputs+extra)
    assert refs.shape==(24,3) and len(set(map(tuple,refs)))==24
    rows,output,raw,stats = prepare(model,refs)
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
        try:
            for step,side in enumerate(ORDER):
                target = np.asarray(fit['targets'][str(seed)][step])
                before = fingerprint(state)
                changes = apply(model,state,side,target,mode,rows,output,raw)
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
