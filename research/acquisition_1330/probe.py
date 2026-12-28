"""Select from inputs first, obtain each answer only after an explicit choice."""
from pathlib import Path
import sys
from train import read,save,fit_model,tasks,memory,choose,predict,ARMS


def ask(mem,models,arm,pool,answer):
    left=list(range(len(pool)))
    order=[]
    for step in range(4):
        index=choose(mem,models,arm,[pool[j] for j in left])
        pos=left.pop(index)
        order.append(pos)
        mem.write((pool[pos],answer(pos)),mem.version)
        if step in (1,3):
            yield list(order),mem.snapshot()


def run(dest,seed,fit):
    weights,trace=fit_model(int(seed))
    models={'learned':weights['learned']}
    records={}
    for key,lessons,pool,labels,questions,_,_,_ in tasks(fit):
        item=dict(start=predict(memory(lessons),models,questions))
        for arm in ARMS:
            mem=memory(lessons)
            path={}
            for order,state in ask(mem,models,arm,pool,labels.__getitem__):
                path[str(len(order))]=predict(mem,models,questions)
            item[arm]=dict(order=order,state=state,path=path)
        records[key]=item
    save(dest,seed+'.json.gz',dict(trace=trace,records=records))
    print('Completed adaptive episodes',seed,len(records))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
