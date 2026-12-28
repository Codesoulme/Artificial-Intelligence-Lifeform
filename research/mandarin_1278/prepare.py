"""Export synthetic text and discrete choices only. Original T958/T959 outputs stay read-only."""
from pathlib import Path
import json
import hashlib
import gzip
import sys
import numpy as np

LOCK={
    'grounded_958':{'feedback.json':'789f2b06da9a6e5f749e16eda0bcd5c7808fe8fae7c5b6313346263d858d2385',
                    'tests.json':'a25696d9bcff582925c1aaba1f2bb8260d36e433de8d317f2c6385597c3c04b7'},
    'reuse_959':{'input.json':'733f982d2952848833f3d1ba2c28819ce43d024cdfeccef3353a7ea62515e382',
                 'read0.npz':'9858da777ab8e22e5c6b4ab316485f78aae440b6dec0476bb5226f357035fea2',
                 'read1.npz':'8f8a5a5f224535ee5ad37657ec5948931332f378059611128424b69e5c9c558d',
                 'read2.npz':'6ca42dcb0022e6f410a8ced92ebe9c3a62d480a7bbb0021b060877cbb4f9feec'}}


def export(dest,src):
    for folder,entries in LOCK.items():
        base=src/folder/'evidence'
        for name,expected in entries.items():
            rec=Path(name).stem if name.endswith('.npz') else 'prepare'
            receipt=json.loads((base/(rec+'.receipt')).read_bytes())
            assert receipt['error'] is None
            assert hashlib.sha256((base/name).read_bytes()).hexdigest()==receipt['outputs'][name]==expected
    base=src/'reuse_959/evidence'
    data=src/'grounded_958/evidence'
    old=json.loads((data/'feedback.json').read_bytes())
    tests=json.loads((data/'tests.json').read_bytes())
    raw=json.loads((base/'input.json').read_bytes())
    assert old['letters'][:-2]==raw['letters'] and len(raw['letters'])==33
    assert old['inputs']==raw['feedback']
    sentences=[]
    for i,s in enumerate(old['teach']):
        teaching={}
        for key,mode in [('normal','distinct'),('reverse','reverse')]:
            bank=old['inputs'][mode]
            values=bank['values'][i]
            assert values==old['inputs']['distinct']['values'][i] and len(set(values))==3
            teaching[key]=values.index(bank['reply'][i])
            assert old['inputs']['equal']['values'][i][teaching[key]]==old['inputs']['equal']['reply'][i]
        sentences.append(dict(text=s,part='ask',**teaching))
    for verb in ('say','provide'):
        section=tests[verb]
        assert len(section)==108
        for i,(s,y) in enumerate(section):
            exposed='方位' not in s
            part=('ask' if i%2==0 else 'omit') if verb=='say' and exposed else (
                'say' if verb=='say' else 'matched' if exposed else 'new')
            sentences.append(dict(text=s,normal=y,reverse=section[i^2][1],part=part))
    phrases=sorted(set(s for pair in raw['inputs'] for s in pair))
    weights={}
    for k in range(3):
        with np.load(base/f'read{k}.npz',allow_pickle=False) as z:
            for kind in ('trained','random'):
                w=z[kind+'scores']
                assert w.shape==(len(phrases),33,3) and np.isfinite(w).all()
                weights[kind+str(k)]=w
    ask=[]
    test=[]
    for r,pair in zip(sentences,raw['inputs'],strict=True):
        segments=r['text'].rstrip('。').split('，')
        assert pair==[next(s[1:] for s in segments if s[0]==c) for c in '请勿']
        if r['part']=='omit':
            continue
        i,j=map(phrases.index,pair)
        r['votes']={}
        for name,w in weights.items():
            a,b=w[i],w[j]
            vals=(a[:,None,:]+b[None,:,:]).reshape(1089,3).argmax(1)
            left,right=a.tolist(),b.tolist()
            check=[max(range(3),key=lambda k:u[k]+v[k]) for u in left for v in right]
            assert vals.tolist()==check
            r['votes'][name]=''.join(map(str,check))
        (ask if r['part']=='ask' else test).append(r)
    assert len(ask)==28 and len(test)==168
    package=dict(letters=raw['letters'],items=ask,distinct=raw['feedback']['distinct']['values'],
                 equal=raw['feedback']['equal']['values'])
    dest.mkdir(exist_ok=True)
    for name,value in [('support',package),('transfer',test)]:
        payload=json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
        with (dest/(name+'.json.gz')).open('xb') as f:
            f.write(gzip.compress(payload,mtime=0))
    print('Verified old receipts and exported discrete synthetic votes.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    export(Path(sys.argv[1]),Path(sys.argv[2]))
