"""Editable memory indexed by blocks of observations."""
from pathlib import Path
import sys
import time
import json
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from revision_1325.train import (read,save,digest,SEEDS,stream,estimate,samples,KEYS,NAMES,
    decide,fingerprint,EditableMemory,Node,combine,replace,matrix_bytes,readings)

MAIN='blocks'
WIDTH=32


def train():
    return dict(seed=761326,lengths=[31,32,33,64,512,2048],cases=['own','echo'])


def cases(fit):
    rng=np.random.default_rng(fit['seed'])
    for n in fit['lengths']:
        for mode in fit['cases']:
            books={}
            for j,k in enumerate(KEYS):
                size=n if not j else 6
                a,b,_,_=stream(rng.random((4,size,1)),.08)
                c=mode=='echo' if not j else j%2
                books[k]=list(zip(a[:,0].tolist(),(a if c else b)[:,0].tolist()))
            yield f'{n}/{mode}',books


def flip(pair):
    return pair[0],1-pair[1]


def edits(n):
    return [0,n-1,min(31,n-1),min(32,n-1),n//2,n,0]


def sequence(books):
    a=list(books['a'])
    n=len(a)
    for j,i in enumerate(edits(n)):
        if j==5:
            a.append((1,0))
        else:
            a[i]=None if j in (4,6) else flip(a[i])
        yield i,a[i]


class Replay(EditableMemory):
    def __init__(self,params):
        super().__init__(params)
        self.ops={(x,y):self._leaf((x,y)).matrix for x in range(2) for y in range(2)}
        self.scanned=0

    def _check(self,pair):
        if pair is not None:
            if not isinstance(pair,(list,tuple)) or len(pair)!=2 or any(type(x)!=int or x not in (0,1) for x in pair):
                raise ValueError('invalid pair')
            return tuple(pair)

    def _project(self,key,d):
        if d is None:
            self.model.bank.pop(key,None)
        else:
            state=d/d.sum()
            if not np.isfinite(state).all():
                raise ArithmeticError('invalid likelihood')
            self.model.bank[key]=state

    def _rebuild(self,key,items):
        d=None
        for pair in items:
            if pair is not None:
                d=(self.model.prior if d is None else d)@self.ops[pair]
                d/=d.sum()
        self._project(key,d)

    def _commit(self,key,slot,pair,append):
        if not isinstance(key,str) or not key:
            raise ValueError('invalid address')
        item=self._check(pair)
        items=list(self.slots.get(key,()))
        if append:
            items.append(item)
        else:
            items[slot]=item
        self._rebuild(key,items)
        self.slots[key]=items
        self.scanned=len(items)
        self.version+=1
        return self.scanned

    @classmethod
    def restore(cls,snap):
        body=snap['body']
        if body['format']!=1 or snap['checksum']!=fingerprint(body):
            raise ValueError('damaged state')
        new=cls(body['params'])
        for key,items in body['slots'].items():
            if not isinstance(key,str) or not key or not items:
                raise ValueError('invalid address')
            pairs=[new._check(row) for row in items]
            new._rebuild(key,pairs)
            new.slots[key]=pairs
        if type(body['version'])!=int or body['version']<sum(map(len,new.slots.values())):
            raise ValueError('invalid revision')
        new.version=body['version']
        return new


def block_append(node,matrix):
    if matrix is None:
        return node
    if node is None:
        return Node(matrix.copy())
    m=node.matrix@matrix
    return Node(m/m.max())


class BlockMemory(Replay):
    def _block(self,pairs):
        p=None
        for item in pairs:
            p=block_append(p,self.ops.get(item))
        return p

    def _set(self,key,size,root):
        self._project(key,None if root is None else self.model.prior@root.matrix)
        self.roots[key]=(size,root)

    def _rebuild(self,key,items):
        layer=[self._block(items[i:i+WIDTH]) for i in range(0,len(items),WIDTH)]
        size=1<<(len(layer)-1).bit_length()
        layer.extend([None]*(size-len(layer)))
        while len(layer)>1:
            layer=[combine(l,r) for l,r in zip(layer[::2],layer[1::2])]
        self._set(key,size,layer[0])

    def _commit(self,key,slot,pair,append):
        if not isinstance(key,str) or not key:
            raise ValueError('invalid address')
        item=self._check(pair)
        index,offset=divmod(slot,WIDTH)
        size,root=self.roots.get(key,(1,None))
        if index==size:
            root=combine(root,None)
            size*=2
        if append:
            leaf=root
            pos=index
            half=size//2
            while half and leaf is not None:
                leaf=leaf.left if pos<half else leaf.right
                pos%=half
                half//=2
            block=block_append(leaf,self.ops.get(item))
            scan=1
        else:
            start=index*WIDTH
            items=self.slots[key][start:start+WIDTH]
            items[offset]=item
            block=self._block(items)
            scan=len(items)
        root,depth=replace(root,size,index,block)
        self._set(key,size,root)
        if append:
            self.slots.setdefault(key,[]).append(item)
        else:
            self.slots[key][slot]=item
        self.scanned=scan
        self.version+=1
        return depth


METHODS={'blocks':BlockMemory,'tree':EditableMemory,'replay':Replay}


def storage(model):
    return sum(matrix_bytes(root) for _,root in model.roots.values())+sum(m.nbytes for m in getattr(model,'ops',{}).values())


def initial(params,books):
    body=dict(format=1,version=sum(map(len,books.values())),params=params,slots=books)
    return json.loads(json.dumps(dict(body=body,checksum=fingerprint(body))))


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
    print('Locked evaluation archives',len(result))
