"""Fit discrete mappings by querying a binary answer simulator."""
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,digest,save
from compose_1277.learner import build,ask

MAIN=('trained0','trained1','trained2')
KEYS=MAIN+('random0','random1','random2')
TASKS=('normal','reverse')


def matrix(data,name,mode):
    table=[]
    for i,r in enumerate(data['items']):
        address=data[mode][i%4]
        table.append([None if y=='2' else address[int(y)] for y in r['votes'][name]])
    return table


def run(mat,tree,values,truth,policy,limit):
    def reply(i,v):
        return values[i%4][truth[i]]==v
    if policy=='fixed':
        trace=[[i,values[i%4][0],reply(i,values[i%4][0])] for i in range(limit)]
    else:
        if limit is not None:
            def prune(node,n):
                if not n or 'query' not in node:
                    return dict(kept=node['kept'])
                return dict(query=node['query'],yes=prune(node['yes'],n-1),no=prune(node['no'],n-1))
            tree=prune(tree,limit)
        trace=ask(tree,reply)['trace']
    left=list(range(1089))
    states={}
    for pos in range(len(trace)+1):
        if pos:
            i,v,yes=trace[pos-1]
            left=[j for j in left if (mat[i][j]==v)==yes]
        if pos in (0,1,4,8):
            states[str(pos)]=left
    for k in ('1','4','8'):
        states.setdefault(k,left)
    states['end']=left
    return dict(trace=trace,states=states)


def train():
    data=read(ROOT/'support.json.gz')
    result={}
    for key in KEYS:
        dist=matrix(data,key,'distinct')
        equal=matrix(data,key,'equal')
        dt,et=build(dist),build(equal)
        for task in TASKS:
            truth=[r[task] for r in data['items']]
            active=run(dist,dt,data['distinct'],truth,'active',None)
            n=min(8,len(active['trace']))
            fixed=run(dist,None,data['distinct'],truth,'fixed',n)
            control=run(equal,et,data['equal'],truth,'equal',n)
            manual=[data['letters'].index(c) for c in ('只别' if task=='normal' else '别只')]
            mismatch=[sum(int(r['votes'][key][j])!=r[task] for r in data['items']) for j in range(1089)]
            full=[j for j,x in enumerate(mismatch) if x==0]
            result[key+'/'+task]=dict(active=active,fixed=fixed,equal=control,full=full,
                manual=[33*manual[0]+manual[1]],supportMin=min(mismatch),
                endMismatch=sorted(set(mismatch[j] for j in active['states']['end'])))
    return result


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    before=time.perf_counter_ns()
    result=train()
    duration=time.perf_counter_ns()-before
    if len(sys.argv)==1:
        assert result==read(ROOT/'results/fit.json')
    else:
        save(Path(sys.argv[1]),'fit.json',result)
        save(Path(sys.argv[1]),'fit-time.json',dict(ns=duration))
    print('Locked Mandarin feedback paths',len(result))
