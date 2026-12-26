"""T1217. Bind the task embedding to mixed content before the shared key projection."""
from pathlib import Path
from types import FunctionType
import sys,json,hashlib,gzip
import numpy as np
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'projection_1212'
sys.path.insert(0,str(PREV))
import project,train
from project import net,prior,SEEDS,TRAINED,lesson,blind,learn,mixture,objective,fingerprint,schedule
from pool import OPTIONS


def stop():
    project.stop()
    if any((d/'STOP').exists() for d in (HERE,HERE/'evidence',HERE/'results',PREV/'results',HERE.parent/'sign_1213',HERE.parent/'selfread_1215',HERE.parent/'boundary_1216',HERE.parent/'center_1214')):
        raise SystemExit('STOP')


def archive(key):
    root=PREV/'results';buf=(root/key).read_bytes()
    if not key.endswith('.gz'):buf=buf.replace(b'\r\n',b'\n')
    assert hashlib.sha256(buf).hexdigest()==json.loads((root/'records.json').read_bytes())[key]
    return json.loads(gzip.decompress(buf) if key.endswith('.gz') else buf)


def restore(base,gate,seed,arm,trained):
    stop();p,w,meta=project.load(base,gate,seed,arm)
    assert json.loads((trained/'train.json').read_bytes())==archive(f'{seed}-{arm}-s96/train.json')
    update,_,_=train.resume(trained,meta,96)
    for a in update.values():a.flags.writeable=False
    meta.update(projection=fingerprint(update))
    return p,w,update,meta


def unchanged(meta,p,w,update):
    assert meta['shared']==fingerprint(p) and meta['gate']==fingerprint({'w':w})
    assert meta['projection']==fingerprint(update)


def run(params,w,arm,update,batch,enabled,*,state=None,mode='exact',grad=False):
    stop();assert type(enabled) is bool
    calls=[]
    def bind(p,tokens,gate,arm):
        mixed,alpha=mixture(p,tokens,gate,arm)
        calls.append(enabled)
        if enabled:
            cue=net.norm(p['tokens'][tokens.reshape(-1,3)[:,2]])
            mixed=mixed*cue
        return mixed,alpha
    # Replace only the local mixture hook in a fresh function. No module globals are modified.
    native=project.run
    fn=FunctionType(native.__code__,dict(native.__globals__,mixture=bind,stop=stop),
                    native.__name__,native.__defaults__,native.__closure__)
    fn.__kwdefaults__=native.__kwdefaults__
    result=fn(params,w,arm,update,batch,state=state,mode=mode,grad=grad)
    assert calls==[enabled,enabled] and project.mixture is mixture
    return result
