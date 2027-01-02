"""Post-hoc check over frozen T1421–1429 snapshots. Run with python -B verify.py 1421 <output directory>."""
import gzip
import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from stateonly_1420.train import scenario,labels,questions,answers,read
from extend288_1429.train import questions96


def encode(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def packet(texts,x):
    return dict(questions=[texts[i:i+16] for i in range(0,len(texts),16)],observations=x.tolist())


def materials(seed):
    _,truth,roles,_,_,obs = scenario(seed)
    code = labels(seed+500000)
    old = questions(seed+500000,roles,code,'extra')[6144:6656]
    combinations = [x for x in itertools.product(range(4),repeat=4) if x[2]!=x[3]]
    assert len(set(combinations))==192
    rng = np.random.default_rng(73010000+seed)
    fresh = np.stack([rng.permutation(combinations) for _ in range(16)],1)
    values = rng.integers(2,size=(192,16,8))
    for lane in range(16):
        used = {tuple(np.r_[r,x]) for r,x in zip(np.tile(roles[384:,lane],(2,1)),obs[:,lane],strict=True)}
        for t,(room,lamp,off,on) in enumerate(fresh[:,lane]):
            x = values[t,lane]
            switch = 4+truth[lane,room,4+lamp]
            while True:
                x[:4] = rng.permutation(4)
                other = x.copy()
                other[switch] ^= 1
                if not any(tuple(np.r_[fresh[t,lane],v]) in used for v in (x,other)):
                    break
    flip = values.copy()
    t,i = np.indices((192,16))
    flip[t,i,4+truth[i,fresh[:,:,0],4+fresh[:,:,1]]] ^= 1
    x = np.concatenate((values,flip))
    expected = answers(truth,np.tile(fresh,(2,1,1)),x)
    assert (expected[:192]!=expected[192:]).all()
    texts = questions96(seed+73020000,fresh,code,'extra')
    return [packet(old,obs),packet(texts,x)],truth,code,fresh,x,expected


def physical(state,bank,code,truth,fresh,x):
    addresses = (np.array(bank)@np.array(state["matrix"])).argmax(2).reshape(16,4,8)
    canonical = np.full_like(truth,-1)
    for lane,groups in enumerate(state['names']):
        positions = [[items.index(key) if key in items else -1 for key in code[lane][kind][:4]]
                     for kind,items in enumerate(groups)]
        for room,slot in enumerate(positions[0]):
            if slot<0:
                continue
            row = addresses[lane,slot]
            for j,kind in enumerate((2,1)):
                for k,pos in enumerate(positions[kind]):
                    if pos>=0:
                        canonical[lane,room,4*j+k] = row[4*j+pos]
    r = np.tile(fresh,(2,1,1))
    v = canonical[np.arange(16),r[:,:,0]]
    idx = np.stack((4+r[:,:,1],r[:,:,2],r[:,:,3]),axis=-1)
    lamp,off,on = np.take_along_axis(v,idx,2).transpose(2,0,1)
    t,i = np.indices(lamp.shape)
    pred = x[t,i,np.where(x[t,i,4+lamp],on,off)]
    pred[np.minimum(np.minimum(off,on),lamp)<0] = -1
    return pred,int((canonical==truth).all(2).sum()),int((canonical!=truth).sum())


def verify(n,proc):
    path, = ROOT.glob('*_'+str(n))
    data = path/'results'
    records = read(data/'records.json')
    design = read(data/'revisions.json')['a']['design.lock']
    sources = read(data/'sources.json')
    for base,manifest in ((data,records),(path,design),(ROOT.parent,sources)):
        for key,value in manifest.items():
            assert digest(base/key)==value,(key,value)
    assert digest(data/'fit.json')==digest(ROOT/'stateonly_1420/results/fit.json')
    batches = sorted(data.glob('28*.json.gz'))
    assert set(records)=={p.name for p in batches}|{'fit.json','score.json','decisions.json.gz'}
    def ask(obj):
        proc.stdin.write(encode(obj)+b'\n')
        proc.stdin.flush()
        return json.loads(proc.stdout.readline())
    report = dict(sources=len(sources),design=len(design),records=len(records),files={})
    for seed in (282000,283000):
        public = read(data/'fit.json')['models'][str(seed)]
        packets,truth,code,fresh,x,expected = materials(seed)
        reference = answers(truth,np.tile(scenario(seed)[2][384:],(2,1,1)),np.asarray(packets[0]["observations"]))
        assert ask(dict(public=public,packets=packets)) is True
        for p in batches:
            if not p.name.startswith(str(seed)):
                continue
            doc = read(p)
            details = {}
            for t,state,original,size in zip(doc['checks'],doc['states'],doc['predictions'],doc['sizes'],strict=True):
                assert len(encode(state))==size
                end = t==doc['checks'][-1]
                replies = ask(dict(state=state,count=1+int(end)))
                assert replies[0]==original,(n,p,t)
                prior = np.asarray(original)==reference
                details[str(t)] = int((prior[:32]&prior[32:]).sum())
                if end:
                    direct,full,wrong = physical(state,public['bank'],code,truth,fresh,x)
                    assert direct.tolist()==replies[1],(n,p,t)
                    ok = direct==expected
                    pairs = (ok[:192]&ok[192:]).sum(0).tolist()
                    report['files'][p.name] = dict(original=details,full=full,bad_addresses=wrong,
                        fresh=sum(pairs),lanes=pairs,answers_sha256=hashlib.sha256(encode(replies[1])).hexdigest())
    assert len(report['files'])==len(batches)
    return report


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    n = int(sys.argv[1])
    assert 1421<=n<=1429
    with subprocess.Popen([sys.executable,'-I','-B',str(HERE/'reader.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        result = verify(n,proc)
        proc.stdin.close()
        assert proc.wait(timeout=10)==0
    dest = Path(sys.argv[2])
    dest.mkdir(exist_ok=True)
    content = encode(result)+b'\n'
    output = dest/f'{n}.json'
    if output.exists():
        assert output.read_bytes()==content
    else:
        output.write_bytes(content)
    print(n,'blind readback passed',len(result['files']))
