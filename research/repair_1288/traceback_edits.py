"""Backward slice for unary dependencies. No target labels or original answers."""
from bisect import bisect_left


def location(edit,bits):
    slot=edit['slot']
    return edit['base']^(bits[slot] if slot is not None else 0)


def apply_edit(edit,state,bits):
    k=location(edit,bits)
    method=edit['method']
    inc=edit['n']
    if method=='set':
        return k,inc
    assert method in ('other','self')
    return k,(state[k^(method=='other')]+inc)%4


class Journal:
    def __init__(self,initial):
        self.initial=initial[:]
        self.by_key={}
        self.edits=[]

    def append(self,edit):
        self.by_key.setdefault((edit['slot'],edit['base']),[]).append(len(self.edits))
        self.edits.append(edit.copy())

    def recover(self,bits):
        # Find the last writer strictly before a given time. Changing a bit
        # changes which postings match, including when a writer moves away.
        seen=set()
        links=[]
        reads=0
        memo={}
        def resolve(dest):
            nonlocal reads
            cutoff=len(self.edits)
            path=[]
            while True:
                index=-1
                for slot,sign in enumerate(bits):
                    hits=self.by_key.get((slot,dest^sign),[])
                    p=bisect_left(hits,cutoff)
                    reads+=1
                    if p:
                        index=max(index,hits[p-1])
                hits=self.by_key.get((None,dest),[])
                p=bisect_left(hits,cutoff)
                reads+=1
                if p:
                    index=max(index,hits[p-1])
                if index<0:
                    value=self.initial[dest]
                    break
                if index in memo:
                    value=memo[index]
                    break
                seen.add(index)
                e=self.edits[index]
                links.append([dest,cutoff,index])
                if e['method']=='set':
                    value=e['n']
                    memo[index]=value
                    break
                path.append((index,e['n']))
                dest^=int(e['method']=='other')
                cutoff=index
            for i,delta in reversed(path):
                value=(value+delta)%4
                memo[i]=value
            return value
        values=[resolve(i) for i in range(len(self.initial))]
        return dict(values=values,used=sorted(seen),links=links,queries=reads)
