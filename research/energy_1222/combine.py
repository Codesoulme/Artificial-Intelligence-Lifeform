"""Merge four disjoint measurement jobs."""
from pathlib import Path
import json,gzip,sys


def combine(pieces):
    assert len(pieces)==4
    batches=[];times=[];header=None
    for i,p in enumerate(pieces):
        doc=json.loads(gzip.decompress((p/'trace.json.gz').read_bytes()))
        rows=doc.pop('batches')
        if header is None:header=doc
        assert header==doc and [r['start'] for r in rows]==[4*i,4*i+2]
        batches.extend(rows)
        times.extend(json.loads((p/'time.json').read_bytes()))
    assert len(times)==8 and all(len(v)==3 for v in times)
    def encode(obj):return (json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    return {'trace.json.gz':gzip.compress(encode(dict(**header,batches=batches)),mtime=0),'time.json':encode(times)}


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    dest,*parts=map(Path,sys.argv[1:]);outputs=combine(parts)
    dest.mkdir()
    for name,raw in outputs.items():(dest/name).write_bytes(raw)
