"""Run one of the two independent axes, with an identical shared model and all methods."""
import sys,json
from pathlib import Path
dest,folder,b,i,one,many,a=sys.argv[1:]
sys.path.insert(0,str(Path(folder).resolve()))
import evaluate as e
from teach import prior,read_base,hashes,fingerprint,guard
batch,index,axis=map(int,(b,i,a));out=Path(dest);guard();out.mkdir(exist_ok=False)
assert axis in (0,1) and batch in (0,1) and index in range(8)
bases={};ids={}
for condition,folder in zip(('single','multi'),map(Path,(one,many)),strict=True):
    meta=json.loads((folder/'train.json').read_bytes())
    assert meta['condition']==condition and meta['seed']==278000+1000*batch and meta['end']==96 and meta['sources']==hashes()
    p=read_base(folder/'shared.npz')[0]
    for array in p.values():array.flags.writeable=False
    ids[condition]=fingerprint(p);assert ids[condition]==meta['finish'][0]
    bases[condition]=p
case,timing=e.run_case(bases,e.world(batch,index,axis))
assert {k:fingerprint(p) for k,p in bases.items()}==ids
prior.dump(out/'trace.json.gz',dict(batch=batch,index=index,shared=ids,cases=[case],arms=e.ARMS))
prior.dump(out/'time.json',[timing]);print(batch,index,axis,flush=True)
