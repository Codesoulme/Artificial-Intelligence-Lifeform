"""Exercise the thresholds and require both readers to reject altered evidence."""
from pathlib import Path
import copy,sys
from unittest.mock import patch
import analyze,audit


def changed(item,path,value):
    x=copy.deepcopy(item);target=x
    for key in path[:-1]:target=target[key]
    target[path[-1]]=value
    return x


def reject(fn,*args):
    try:fn(*args)
    except AssertionError:return
    raise AssertionError('accepted corrupted record')


def test(root):
    assert analyze.gate(1e-7,.001) and analyze.gate(1e-5,1)
    assert not analyze.gate(.999e-7,1e-6) and not analyze.gate(.999e-5,1)
    s=analyze.analyze(root);audit.verify(root,s);key=analyze.KEYS[0];x=analyze.read(root,key)
    real=analyze.read
    import json
    decompress=audit.gzip.decompress
    for path,bad in [(['timing','future',0,0,0],999),(['singleEvidence',1,'outside'],'mismatch'),
                     (['doubleEvidence',1,'nonvalue'],'mismatch'),(['timing','offGrad',0],'mismatch'),
                     (['layers','2','checks',0,'samples',0,0],123),(['layers','4','added',0],1e3)]:
        modified=changed(x,['trials',0,*path],bad)
        with patch.object(analyze,'read',lambda p,k:modified if k==key else real(p,k)):
            reject(analyze.analyze,root)
        with patch.object(audit.gzip,'decompress',lambda raw:json.dumps(modified).encode() if json.loads(decompress(raw))==x else decompress(raw)):
            reject(audit.verify,root,s)
    reject(audit.verify,root,changed(s,['passed'],not s['passed']))
    print('Both readers rejected six trace mutations. Decision and threshold checks passed.')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    test(Path(sys.argv[1]) if len(sys.argv)>1 else analyze.STORE)
