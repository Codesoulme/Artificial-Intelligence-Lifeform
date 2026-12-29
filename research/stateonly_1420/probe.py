"""Pass only serialized public parameters, online state and the requested observations to each child."""
from pathlib import Path
import sys
import json
import hashlib
import subprocess
import numpy as np
from train import ROOT,read,save,scenario,labels,questions,MODES


def encode(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf8')


def call(model,mode,state,texts,x,y=None):
    request = dict(public=model,mode=mode,state=state,questions=texts,observations=x.tolist())
    if y is not None:
        request['feedback'] = y.tolist()
    result = subprocess.run([sys.executable,'-I','-B','-X','utf8',str(ROOT/'learner.py')],
                            input=encode(request),stdout=subprocess.PIPE,check=True)
    return json.loads(result.stdout)


def run(dest,seed,fit):
    model = fit['models'][str(seed)]
    _,_,roles,x,y,q = scenario(seed)
    raw = questions(seed+500000,roles,labels(seed+500000),'extra')
    texts = [raw[i:i+16] for i in range(0,len(raw),16)]
    def teach(start,stop,state=None):
        return call(model,'teach',state,texts[start:stop],x[start:stop],y[start:stop])
    full = teach(0,384)
    half = teach(0,192)
    restored = teach(192,384,half)
    assert encode(full)==encode(restored)
    assert set(restored)=={'matrix','names'}
    names,matrix = restored['names'],restored['matrix']
    altered = dict(continuous=full,restored=restored,repeat=restored,half=half,
        zero=dict(names=names,matrix=np.zeros_like(matrix).tolist()),
        other=dict(names=names,matrix=matrix[1:]+matrix[:1]),
        rotate=dict(names=[[s[1:]+s[:1] for s in row] for row in names],matrix=matrix),
        empty=dict(names=[[[],[],[]] for _ in names],matrix=matrix))
    packet = texts[384:416]*2+texts[416:]
    observations = np.concatenate([q,q[:32]])
    predictions = {m:call(model,'read',altered[m],packet,observations) for m in MODES}
    assert predictions['restored']==predictions['continuous']==predictions['repeat']
    record = dict(first=half,state=restored,full_sha256=hashlib.sha256(encode(full)).hexdigest(),
                  size=len(encode(restored)),predictions=predictions)
    save(dest,str(seed)+'.json.gz',record)
    print('Fresh-process intervention checks',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,unused1,unused2,seed,unused3,fit = sys.argv[1:]
    run(Path(dest),int(seed),read(Path(fit)))
