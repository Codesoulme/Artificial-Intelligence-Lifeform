"""Use only decoded fast-state values to reconstruct past queries."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from askstate_1389.train import read, save, request, replay, teacher, substitute, comparison, tasks
from livewrite_1285.probe import inspect, write, ARMS
from response_1267.probe import Reader, check, net, stamp, reset, np, fingerprint
from cycle_1268.stream import layout


def retrieve(step):
    return [np.array(r['score'])[:6].sum(1).argmax(1).tolist() for r in step['reads']]


def traverse(memory,nodes,leaves,table,gates):
    lookup = memory[:,:,table]
    rows = np.arange(32)[:,None]
    values = lookup[:,rows,leaves]
    branches = gates[lookup[:,rows,nodes]]
    width = 64
    while width:
        values = np.where(branches[:,:,width-1:2*width-1],values[:,:,1::2],values[:,:,::2])
        width //= 2
    return values[:,:,0].tolist()


def run(dest, base, gate, seed, trained, fit):
    check()
    model = Reader(base, gate, seed, 'cue', trained)
    start = fingerprint(model.p)
    turn = int(seed == 283000)
    items = layout(turn)[::1-2*turn]
    histories = fit['records']
    assert len(histories) == len(ARMS) == len(set(map(tuple, items))) == 8
    state = net.start(model.p, len(histories))
    size = sum(array.nbytes for array in state.values()) // len(histories)
    steps = []

    def teach(batch, slot, values, count, init):
        check()
        before = [stamp(batch, i) for i in range(8)]
        stats = [None] * 8
        for value in sorted(set(values)):
            destinations = [slot if x == value else None for x in values]
            evidence = write(model, batch, items, destinations, value, count, init)
            for j, address in enumerate(destinations):
                if address is not None:
                    stats[j] = evidence[j]
        return dict(slot=slot, values=values, before=before, stats=stats,
                    after=[stamp(batch, i) for i in range(8)], reads=inspect(model, batch, items))

    try:
        tutors = [teacher(j,h) for j,h in enumerate(histories)]
        for slot in range(6):
            past = retrieve(steps[-1]) if slot else [[] for _ in histories]
            values = [request(h['votes'],past[j][:slot],tutors[j],(slot+j)%4)
                      for j,h in enumerate(histories)]
            steps.append(teach(state,slot,values,slot+1,True))
            del past,values
        final = retrieve(steps[-1])
        results = []
        for j,record in enumerate(histories):
            routes = dict(live=replay(record['votes'],final[j]),single=replay(record['votes'],final[j][:1]),
                          direct=comparison(j,record,False),random=comparison(j,record,True))
            tree = tasks(record['index'],j,seed)
            outputs = {}
            for name,path in routes.items():
                pick = path['choice']
                outputs[name] = None if pick is None else traverse(*tree,record['tables'][pick],np.array([0,1,0,0]))
            results.append(dict(routes=routes,outputs=outputs))
        marks = [stamp(state,i) for i in range(8)]
        branch = {k:v.copy() for k,v in state.items()}
        try:
            edits = [substitute(h['votes'],final[j][0]) for j,h in enumerate(histories)]
            intervention = teach(branch,0,edits,6,False)
            other = retrieve(intervention)
            intervention['routes'] = [replay(h['votes'],other[j]) for j,h in enumerate(histories)]
        finally:
            reset(branch)
        assert all(not v.any() for v in branch.values())
        assert marks==[stamp(state,i) for i in range(8)]
        model.check()
        assert fingerprint(model.p)==start
    finally:
        reset(state)
    assert all(not v.any() for v in state.values())
    save(dest,str(seed)+'.json.gz',dict(seed=seed,items=items,steps=steps,branch=intervention,results=results,
                                        bytes=size,weights=start,projection=model.projection,extra=model.extra))
    print('Checked four-layer question replay and intervention',seed)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest, base, gate, seed, trained, fit = sys.argv[1:]
    run(Path(dest), Path(base), Path(gate), int(seed), Path(trained), read(Path(fit)))
