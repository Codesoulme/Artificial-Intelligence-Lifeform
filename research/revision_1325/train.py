"""Editable keyed memories with persistent paths and independent local clocks."""
from pathlib import Path
import time
import sys
import json
from typing import NamedTuple
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from population_1324.train import read,save,digest,SEEDS,stream,estimate,samples,Memory,fingerprint,NAMES,decide

MAIN='binary'
KEYS=tuple('abcdefgh')
CASES={'echo':[1]*8,'own':[0]*8,'pairs':[0,1]*4}


def train():
    return dict(seed=761325,lengths=[8,64,512],cases=CASES,count=8)


def histories(fit):
    rng=np.random.default_rng(fit['seed'])
    for n in fit['lengths']:
        for case in ('echo','own','pairs'):
            for j in range(fit['count']):
                books={}
                for k,c in zip(KEYS,fit['cases'][case]):
                    size=n+1 if k=='a' else 6
                    a,b,_,_=stream(rng.random((4,size,1)),.08)
                    books[k]=list(zip(a[:,0].tolist(),(a if c else b)[:,0].tolist()))
                extra=books['a'].pop()
                good=books['a'][0]
                books['a'][0]=(good[0],1-good[1])
                yield f'{n}/{case}/{j}',books,good,extra


class Node(NamedTuple):
    matrix: np.ndarray
    left: object=None
    right: object=None


def combine(left,right):
    if left is None and right is None:
        return None
    if left is None or right is None:
        return Node((left or right).matrix,left,right)
    m=left.matrix@right.matrix
    scale=m.max()
    if not scale>0:
        raise ArithmeticError('zero likelihood')
    return Node(m/scale,left,right)


def replace(node,size,i,leaf):
    if size==1:
        return leaf,0
    left,right=(node.left,node.right) if node is not None else (None,None)
    half=size//2
    if i<half:
        left,count=replace(left,half,i,leaf)
    else:
        right,count=replace(right,half,i-half,leaf)
    return combine(left,right),count+1


def matrix_bytes(node):
    seen=set()
    def visit(n):
        if n is None:
            return 0
        count=0 if id(n.matrix) in seen else n.matrix.nbytes
        seen.add(id(n.matrix))
        return count+visit(n.left)+visit(n.right)
    return visit(node)


class EditableMemory:
    def __init__(self,params):
        self.model=Memory(params)
        self.roots={}
        self.slots={}
        self.version=0

    def _leaf(self,pair):
        if pair is None:
            return None
        if not isinstance(pair,(tuple,list)) or len(pair)!=2 or any(type(v)!=int or v not in (0,1) for v in pair):
            raise ValueError('expected a pair of bits')
        a,b=pair
        m=self.model
        emission=(m.left==a)*(m.copy*(a==b)+(1-m.copy)*(m.right==b))
        return Node(m.jump*emission)

    def _commit(self,key,slot,pair,append):
        if not isinstance(key,str) or not key:
            raise ValueError('invalid address')
        leaf=self._leaf(pair)
        size,root=self.roots.get(key,(1,None))
        if slot==size:
            root=combine(root,None)
            size*=2
        root,count=replace(root,size,slot,leaf)
        if root is not None:
            d=self.model.prior@root.matrix
            d/=d.sum()
            if not np.isfinite(d).all():
                raise ArithmeticError('invalid state')
            self.model.bank[key]=d
        else:
            self.model.bank.pop(key,None)
        self.roots[key]=(size,root)
        item=None if pair is None else tuple(pair)
        if append:
            self.slots.setdefault(key,[]).append(item)
        else:
            self.slots[key][slot]=item
        self.version+=1
        return count

    def append(self,key,pair):
        if pair is None or not isinstance(key,str):
            raise ValueError('missing input')
        slot=len(self.slots.get(key,()))
        self._commit(key,slot,pair,True)
        return slot

    def patch(self,key,slot,expected,pair=None):
        if type(expected)!=int or expected!=self.version:
            raise ValueError('stale revision')
        if type(slot)!=int or not isinstance(key,str) or not 0<=slot<len(self.slots.get(key,())) or self.slots[key][slot] is None:
            raise ValueError('inactive position')
        return self._commit(key,slot,pair,False)

    def read(self,key):
        return self.model.read(key)[:,0]

    def snapshot(self):
        body=dict(format=1,params=self.model.params,version=self.version,slots=self.slots)
        return dict(body=json.loads(json.dumps(body)),checksum=fingerprint(body))

    @classmethod
    def restore(cls,snapshot):
        body=snapshot['body']
        if body['format']!=1 or fingerprint(body)!=snapshot['checksum']:
            raise ValueError('damaged state')
        new=cls(body['params'])
        for key,items in body['slots'].items():
            for i,pair in enumerate(items):
                new._commit(key,i,pair,True)
        if type(body['version'])!=int or body['version']<new.version:
            raise ValueError('invalid revision')
        new.version=body['version']
        return new


def readings(model):
    return np.stack([model.read(k) for k in KEYS])


def change(model,slot,pair=None):
    others={k:d.tobytes() for k,d in model.model.bank.items() if k!='a'}
    work=model.patch('a',slot,model.version,pair)
    assert others=={k:d.tobytes() for k,d in model.model.bank.items() if k!='a'}
    assert 2**work==model.roots['a'][0]
    return work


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
