"""Fit two fast matrices, then use only the normal four output scores."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from jointfast_1401.train import read,save,MODES,ORDER,task,answer
from response_1267.probe import Reader,check,net,reset,np,fingerprint
from scope import blind,OPTIONS
from cycle_1268.stream import layout

SITES = ('m2.F2','m4.F2')
T = net.Tensor


def prepare(model,refs):
    batch = blind(refs[None])
    initial = model.forward(batch,None)
    frozen = {k:T(v) for k,v in model.p.items()}
    x = frozen['tokens'][refs]+frozen['position'][:3]
    for layer in (1,2):
        x = net.block(x,frozen,layer)
    x,_,_,_,gate = net.memory(x,frozen,2,1,24,np.full(24,2),batch[1].astype(x.v.dtype),
                              batch[2],batch[3].astype(x.v.dtype),None,'off',None,check)
    p = {k:T(v.astype(float)) for k,v in model.p.items()}
    scales = np.array([np.linalg.norm(model.p[k].astype(float)) for k in SITES])
    features,projections = [],[]
    for j,k in enumerate(('m2','m4')):
        h = net.gelu(T(initial['keys'][k+'.'][0].astype(float))@p[k+'.F1']).v
        features.append(T(h*scales[j]))
        projections.append((model.p[k+'.out']+model.u[k]).astype(float))
    return p,x.v.astype(float),gate.v[:,2].reshape(24,1).astype(float),features,projections,scales


def forward(data,z):
    p,initial,gate,keys,proj,scales = data
    n = z.shape[0]
    write2 = ((keys[0]@z[:,0])@proj[0])*gate
    terminal = np.array([0.,0.,1.]).reshape(1,1,3,1)
    hidden = (write2.reshape(n,24,1,net.D)*terminal+initial).reshape(n*24,3,net.D)
    for layer in (3,4):
        hidden = net.block(hidden,p,layer)
    # Only the last token of layer four reaches the output. The other two are no longer needed.
    last = hidden[:,2]
    v = net.norm(last)
    q = net.direction(v@p['m4.q'])*1.6
    choice = (v@p['m4.router']).softmax()
    reading = net.gelu(q@p['m4.F1'])@p['m4.F2']
    for j in (0,1):
        key = 'm4.P'+str(j)
        reading = reading+(net.gelu(q@p[key+'a'])@p[key+'b'])*choice[:,j:j+1]
    local = (v@p['m4.local']).softmax()
    entropy = -(local*(local+1.e-9).log()).sum(-1)*.72134752
    gain = net.join_gate(v,entropy,np.zeros((n*24,1)),p['m4.gate'])
    extra = ((keys[1]@z[:,1])@proj[1]).reshape(n*24,net.D)
    terminal_out = last+gain*(reading@p['m4.out']+extra)
    return ((net.norm(terminal_out)*p['final'])@p['tokens'][np.asarray(OPTIONS)].swap()).reshape(n,24,4)


def loss(data,z,targets,grad):
    variables = T(z,track=grad)
    scores = forward(data,variables)
    specific = np.eye(4)[targets]
    short = scores-(scores*specific).sum(2)+.05
    misses = short*((1.-specific)*(short.v>0))
    values = misses.square().sum((1,2))
    if grad:
        values.sum().backward(check)
        assert np.isfinite(variables.g).all()
    return values.v.ravel(),scores.v,variables.g


def differences(data,labels):
    z = np.zeros((1,2,net.K,net.K))
    grad = loss(data,z,labels,True)[2]
    results = []
    for which in (0,1):
        direction = np.zeros_like(z)
        direction[:,which] = grad[:,which]/np.linalg.norm(grad[:,which])
        analytic = float(np.sum(direction*grad))
        eps = 1.e-6
        a,b = [float(loss(data,z+sign*eps*direction,labels,False)[0][0]) for sign in (1,-1)]
        estimate = (a-b)/(2*eps)
        relative = abs(estimate-analytic)/max(1.e-8,abs(analytic))
        assert relative<=.01
        results.append(dict(analytic=analytic,estimate=estimate,relative=relative))
    return results


def apply(model,state,targets,mode,data):
    z = np.zeros((16,2,net.K,net.K))
    m,v = np.zeros_like(z),np.zeros_like(z)
    best = z.copy()
    errors = np.full(16,25)
    minimum = np.full(16,np.inf)
    outputs = np.zeros((16,24,4))
    chosen = np.zeros(16,int)
    for step in range(25):
        check()
        values,scores,grad = loss(data,z,targets,step<24)
        wrong = (scores.argmax(2)!=targets).sum(1)
        keep = (wrong<errors)|((wrong==errors)&(values<minimum))
        minimum[keep],errors[keep] = values[keep],wrong[keep]
        chosen[keep],best[keep],outputs[keep] = step,z[keep],scores[keep]
        if step==24:
            break
        if mode!='joint':
            grad[:,int(mode=='early')] = 0.
        m = .9*m+.1*grad
        v = .999*v+.001*grad**2
        rate = .004 if step<16 else .001
        z -= rate*(m/(1-.9**(step+1)))/(np.sqrt(v/(1-.999**(step+1)))+1.e-8)
        z /= np.maximum(1.,np.sqrt(np.sum(z*z,axis=(1,2,3),keepdims=True)))
    sizes = []
    for j,k in enumerate(SITES):
        state[k][...] = model.p[k].astype(float)+data[-1][j]*best[:,j]
        sizes.append(np.linalg.norm(state[k].astype(float)-model.p[k],axis=(1,2))/data[-1][j])
    return outputs,dict(relative=np.hypot(*sizes).tolist(),early=sizes[0].tolist(),late=sizes[1].tolist(),
        chosen=chosen.tolist(),errors=errors.tolist(),loss=minimum.tolist())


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


def run(dest,base,gate,seed,trained,fit):
    check()
    model = Reader(base,gate,seed,'cue',trained)
    mark = fingerprint(model.p)
    inputs = layout(0)+layout(1)
    extra = [list(v) for v in model.fit['inputs'] if list(v) not in inputs][:8]
    refs = np.array(inputs+extra)
    assert refs.shape==(24,3) and len(set(map(tuple,refs)))==24
    data = prepare(model,refs)
    labels = np.asarray(fit['targets'][str(seed)][0])
    trial = model.forward(blind(refs[None]),None)['scores'].argmax(-1)
    trial[:,:8] = labels[:1]
    stats = dict(gradient=differences(data,trial),scale=data[-1].tolist())
    state = net.start(model.p,16)
    size = sum(v.nbytes for v in state.values())//16
    try:
        initial = measure(model,refs,state)
    finally:
        reset(state)
    results = {}
    for mode in MODES:
        state = net.start(model.p,16)
        static = {k:fingerprint({k:v}) for k,v in state.items() if k not in SITES}
        history = []
        replay = np.asarray(initial['scores']).argmax(2)
        try:
            for step,side in enumerate(ORDER):
                target = np.asarray(fit['targets'][str(seed)][step])
                before = fingerprint(state)
                replay[:,8*side:8*side+8] = target
                predicted,changes = apply(model,state,replay,mode,data)
                del target
                evidence = measure(model,refs,state)
                changes['residual'] = abs(predicted-np.array(evidence['scores'])).max((1,2)).tolist()
                history.append(dict(before=before,**changes,**evidence))
            assert all(fingerprint({k:state[k]})==v for k,v in static.items())
            selected = np.array(history[-1]['scores']).argmax(2)
            predictions = [answer(task(seed,j),selected[:,8*j:8*j+8]).tolist() for j in (0,1)]
            branch = {k:v.copy() for k,v in state.items()}
            try:
                for site in SITES:
                    branch[site][...] = model.p[site]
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
    print('Read joint writes through original scores',seed)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest, base, gate, seed, trained, fit = sys.argv[1:]
    run(Path(dest), Path(base), Path(gate), int(seed), Path(trained), read(Path(fit)))
