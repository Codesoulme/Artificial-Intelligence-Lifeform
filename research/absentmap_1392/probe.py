"""Recover missing options from visible operator addresses; condition on one possible fault."""
from pathlib import Path
import sys
import numpy as np
from train import MODES,read,save,schedule
from earlyask_1391.probe import planner,initial,review


def combine(tables):
    assert len({tuple(t[:12]) for t in tables})==1
    paths = [tables[0][:12]]
    for pos in range(12,24):
        options = sorted({t[pos] for t in tables})
        paths = [p+[slot] for p in paths for slot in options if slot not in p]
    return paths


def compose(tables,visible,sources,operators):
    result = []
    for table in tables:
        ids = [next(i for i,v in enumerate(visible) if v[j]==table[j]) for j in range(12,24)]
        result.append(sources[np.array(ids)[operators],np.arange(256)])
    return np.asarray(result)


def prepare(visible,first,second,tokens,mode):
    options = combine(visible) if mode=='expand' else sorted(visible)
    a = compose(options,visible,first,tokens[0])
    b = compose(options,visible,second,tokens[1])
    choose = planner(a,'robust')
    clean = np.array([initial(0,a,choose,[i,'clean',-1,0])[0] for i in range(len(a))])
    return options,a,b,choose,clean


def decide(machine,reply,read_back,ask):
    tables,a,b,choose,clean = machine
    original = []
    log = []
    for t in range(6):
        q = choose(tuple(original))
        original.append(reply(q,t))
        log.append(q)
    word = read_back(original)
    return [word,log,*recover(machine,word,ask)]


def recover(machine,word,ask):
    _,a,b,choose,clean = machine
    errors = np.zeros(len(a),int)
    for j,y in enumerate(word):
        errors += a[:,choose(tuple(word[:j]))]!=y
    spent = np.minimum(errors,(clean!=word).sum(axis=1))
    support = {i:int(cost) for i,cost in enumerate(spent) if cost<=1}
    choice,checks = review(b,support,ask)
    if choice<0 and (checks[-1][-1] if checks else len(support))>1:
        choice = -2
    return [len(support),choice,checks]


def event(machine,answers,post,kind,turn,inc):
    def reply(q,t):
        return (answers[q]+inc)%4 if kind=='feedback' and t==turn else answers[q]
    def read_back(raw):
        word = raw.copy()
        if kind=='storage':
            word[turn] = (word[turn]+inc)%4
        return word
    def ask(q,t):
        return (post[q]+inc)%4 if kind=='review' and t==turn else post[q]
    return decide(machine,reply,read_back,ask)


def stream(row):
    tables = row['tables']
    outcomes = []
    for removed in range(len(tables)):
        available = [k for k in range(len(tables)) if k!=removed]
        visible = [tables[k] for k in available]
        a,b = (np.asarray(row[label])[available] for label in ('first','second'))
        arms = {}
        for name in MODES:
            engine = prepare(visible,a,b,row['tokens'],name)
            paths = {}
            for side,k in [('missing',removed),('kept',(removed-1)%len(tables))]:
                paths[side] = [event(engine,row['first'][k],row['second'][k],kind,t,d)
                               for _,kind,t,d in schedule(1)]
            arms[name] = dict(options=engine[0],paths=paths)
        outcomes.append(arms)
    return outcomes


def run(dest,seed,fit):
    output = [stream(row) for row in fit['panels'][str(seed)]]
    save(dest,str(seed)+'.json.gz',dict(seed=seed,output=output))
    print('Paired removal complete',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    destination, _, _, number, _, config = sys.argv[1:]
    run(Path(destination),int(number),read(Path(config)))
