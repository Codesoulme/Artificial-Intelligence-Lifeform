"""Feedback-only filtering and adaptive binary queries for a finite set of hypotheses."""
from collections import defaultdict


def concrete(columns,feedback,first,old):
    order=[first]+[i for i in range(len(columns)) if i!=first]
    alive=list(range(len(columns[0])))
    got=0
    result={}
    for count,i in enumerate(order,1):
        reply=feedback(i)
        if reply is not None:
            got+=1
            alive=[r for r in alive if columns[i][r]==reply]
        if count in (1,2,8,old,len(order)):
            result[str(count)]=dict(kept=alive,received=got)
    return result


def proposals(columns,used,alive,width):
    splits=defaultdict(list)
    current=frozenset(alive)
    for i,row in enumerate(columns):
        if i in used:
            continue
        seen=set()
        for value in range(4):
            match=frozenset(k for k in alive if row[k]==value)
            if not match or match==current:
                continue
            key=match if alive[0] in match else current-match
            if key not in seen:
                splits[key].append((i,value,match))
                seen.add(key)
    feasible=[(-min(len(key),len(current-key)),group[0][:2],group[:width])
              for key,group in splits.items() if len(group)>=width]
    return min(feasible)[2] if feasible else []


def inquire(columns,reply,width,flip=-1):
    alive=list(range(len(columns[0])))
    used=set()
    trace=[]
    for _ in range(8):
        batch=proposals(columns,used,alive,width)
        if not batch:
            break
        primary=batch[0][2]
        votes=[]
        questions=[]
        for i,label,subset in batch:
            assert i not in used
            bit=reply(i,label)^(len(used)==flip)
            used.add(i)
            reverse=subset!=primary
            votes.append(bit^reverse)
            questions.append([i,label,bit,reverse])
        majority=sum(votes)>width//2
        alive=[k for k in alive if (k in primary)==majority]
        trace.append(dict(queries=questions,kept=alive))
    return dict(kept=alive,n=len(used),steps=trace)
