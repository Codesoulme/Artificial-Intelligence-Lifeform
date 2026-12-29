"""Store a controlled change in the reference-relative scores of registered inputs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from shapewrite_1403.train import read,save,MODES,ORDER,task,answer,decode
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
    projection = (model.p['m4.out']+model.u['m4']).astype(float)
    dual = np.linalg.pinv(rows,rcond=1.e-10)[:,:16]
    center = np.eye(4)-.25
    codes = []
    for i in range(16):
        signals = np.c_[output@center/scale[i],projection@x.v[i,2]]
        code = np.c_[center,np.zeros(4)]@np.linalg.pinv(signals,rcond=1.e-10)
        assert abs(code@signals[:,:4]-center).max()<1.e-7
        codes.append(code)
    codes = np.asarray(codes)
    size = float(np.linalg.norm(model.p[SITE].astype(float)))
    bound = float(np.linalg.norm(dual,2)*np.sqrt((codes**2).sum(2).max(1).sum()))
    amplitude = float(min(.01,.8*size/bound))
    stats.update(size=size,bound=bound,amplitude=amplitude,
                 inverse_error=float(abs(rows@dual-np.eye(24)[:,:16]).max()))
    return rows,dual,codes*amplitude,stats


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
    return dict(scores=direct.tolist(),reverse=reverse.tolist(),
                gap=float(abs(direct-reverse).max()),stamp=stamp)


def run(dest,base,gate,seed,trained,fit):
    check()
    model = Reader(base,gate,seed,'cue',trained)
    mark = fingerprint(model.p)
    inputs = layout(0)+layout(1)
    extra = [list(v) for v in model.fit['inputs'] if list(v) not in inputs][:8]
    registered = inputs+extra
    assert len(set(map(tuple,registered)))==24
    rows,dual,codes,stats = prepare(model,np.array(registered))
    outside = [[a,b,c] for a in range(16,20) for b in range(24,28) for c in (34,35)
               if [a,b,c] not in registered][:8]
    refs = np.array(registered+outside)
    assert refs.shape==(32,3)
    state = net.start(model.p,16)
    size = sum(array.nbytes for array in state.values())//16
    history = []
    try:
        static = {k:fingerprint({k:v}) for k,v in state.items() if k!=SITE}
        initial = measure(model,refs,state)
        before = np.array(initial['scores'])
        start = model.p[SITE].astype(float)
        for step,side in enumerate(ORDER):
            check()
            idx = np.arange(8)+8*side
            labels = np.asarray(fit['targets'][str(seed)][step])
            old = state[SITE].astype(float)-start
            change = codes[idx,labels]-rows[idx]@old
            state[SITE][...] = start+old+dual[:,idx]@change
            del labels,old,change
            evidence = measure(model,refs,state)
            relative = np.linalg.norm(state[SITE].astype(float)-start,axis=(1,2))/stats['size']
            result = decode(before,np.array(evidence['scores']),stats['amplitude'])
            history.append(dict(**evidence,readout=result,relative=relative.tolist()))
        assert all(fingerprint({k:state[k]})==v for k,v in static.items())
        answers = {}
        for name in MODES:
            values = np.asarray(history[-1]['readout'][name])
            answers[name] = [answer(task(seed,j),values[:,8*j:8*j+8]).tolist() for j in (0,1)]
        branch = {k:v.copy() for k,v in state.items()}
        try:
            branch[SITE][...] = model.p[SITE]
            erased = measure(model,refs,branch)
        finally:
            reset(branch)
        assert not any(v.any() for v in branch.values())
        assert fingerprint(state)==history[-1]['stamp']
        model.check()
        assert fingerprint(model.p)==mark
    finally:
        reset(state)
    assert not any(v.any() for v in state.values())
    save(dest,str(seed)+'.json.gz',dict(seed=seed,refs=refs.tolist(),bytes=size,weights=mark,
        stats=stats,initial=initial,history=history,answers=answers,erased=erased))
    print('Read reference-relative writes and held-out controls',seed)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest, base, gate, seed, trained, fit = sys.argv[1:]
    run(Path(dest), Path(base), Path(gate), int(seed), Path(trained), read(Path(fit)))
