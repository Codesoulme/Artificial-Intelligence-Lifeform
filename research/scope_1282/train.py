"""Fit competing scope hypotheses from directional yes/no feedback."""
from pathlib import Path
from itertools import product
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from acquire_1281.train import stream,rewrite,parent,archive,encode,read,save,digest
from compose_1277.learner import build,ask

MAIN='active'
PREV=ROOT.parent/'acquire_1281/results'


def prior(key):
    assert digest(PREV/key)==read(PREV/'records.json')[key]
    return read(PREV/key)


def variant(row,mode,kind):
    verb,other=('说','跳过') if kind==0 else ('跳过','说')
    def change(s):
        assert s.startswith('这项') and s[3:].startswith(verb)
        c=s[2]
        text=s[3+len(verb):]
        a='这项'+c
        if mode=='plain':
            return s
        if mode in ('negative','combined'):
            return '这项'+('不要' if c=='别' else c)+('马上' if mode=='combined' else '')+verb+text
        if mode=='long':
            return a+'毫不迟疑地'+verb+text
        if mode in ('before','front'):
            return a+('依照' if mode=='before' else '按')+'“'+other+'”'+('栏格式' if mode=='before' else '栏样式')+verb+text
        if mode in ('after','back'):
            return s+'（'+('仿' if mode=='after' else '参照')+'“'+other+'”栏）'
        if mode=='conflict':
            return '这项要'+verb+text
        if mode=='inverse':
            return a+('避免' if c=='要' else '忘了')+verb+text
        raise ValueError(mode)
    t='，'.join(change(s) for s in row['text'][:-1].split('，'))+'。'
    return dict(text=t,normal=row['normal'],reverse=row['reverse'])


def school():
    base,addr=stream()
    items=[]
    for mode in ('plain','negative','long','before','after'):
        for j,style in enumerate(('synA','synB')):
            for i,r in enumerate(base['old'][28:32]):
                ex=variant(rewrite(r,style),mode,j)
                items.append((ex,addr[i],j))
    return items


def rulebook(texts,weights):
    marks={w[0] for w in weights}
    prior_chars=sorted({s[i-1] for t in texts for s in t[:-1].split('，')
                        for i,c in enumerate(s) if i and c in marks})
    return [list(t) for t in product((0,2,-1),(False,True),(False,True),['']+prior_chars)]


def clause(s,weights,rule):
    limit,last,skip,inv=rule
    marks={w[0] for w in weights}
    i=next((i for i,c in enumerate(s) if c in marks),None)
    if i is None:
        return 0
    options=[]
    quoted=False
    for j in range(i+1,len(s)):
        if limit>=0 and j-i-1>limit:
            break
        if s[j] in '“”':
            quoted=s[j]=='“'
        pair=s[i]+s[j]
        if pair in weights and not (skip and quoted):
            options.append(weights[pair])
    if not options:
        return 0
    v=options[-1 if last else 0]
    return (1 if v>0 else -1)*(-1 if i and s[i-1]==inv else 1)


def routes(texts,weights,rules):
    split=[t[:-1].split('，') for t in texts]
    codes={s:np.array([clause(s,weights,r) for r in rules],dtype=np.int8)
           for pair in split for s in pair}
    return np.stack([(codes[a]-codes[b]) for a,b in split])


def select(matrix,feedback):
    tree=build(matrix)
    def trim(node,k):
        if not k or 'query' not in node:
            return dict(kept=node['kept'])
        return dict(query=node['query'],yes=trim(node['yes'],k-1),no=trim(node['no'],k-1))
    return ask(trim(tree,4),feedback)


def follow(matrix,trace):
    kept=list(range(len(matrix[0])))
    states=[kept]
    for i,v,yes in trace:
        kept=[j for j in kept if (matrix[i][j]==v)==yes]
        states.append(kept)
    return states


def train():
    heads=parent('fit.json')
    old=prior('fit.json')
    items=school()
    texts=[r['text'] for r,_,_ in items]
    result={}
    for name,spec in old.items():
        task,order,code=name.split('/')
        w=spec['active']['states'][-1]
        rules=rulebook(texts,w)
        signs=routes(texts,w,rules)
        _,z=encode(texts,[],heads['extended/'+task])
        preds=z.argmax(2)
        matrix=[[items[i][1][preds[i,int(v<0)]] if abs(v)==2 else None for v in row]
                for i,row in enumerate(signs.tolist())]
        def reply(i,v):
            r,table,k=items[i]
            key='normal' if code[k]=='n' else 'reverse'
            return table[r[key]]==v
        active=select(matrix,reply)
        fixed=[[i,items[i][1][0],reply(i,items[i][1][0])] for i in range(len(active['trace']))]
        a=follow(matrix,active['trace'])
        assert a[-1]==active['kept']
        result[name]=dict(weights=w,rules=rules,active=active['trace'],fixed=fixed,
                          adaptive=a,ordered=follow(matrix,fixed))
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
    print('Locked scope hypotheses',len(result))
