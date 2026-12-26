"""Check and join four disjoint T1202 outputs in canonical order."""
import argparse
import gzip
import json
from pathlib import Path


def combine(parts):
    assert len(parts)==4
    header=None;data=[];timings=[]
    for start,folder in zip((0,4,8,12),parts,strict=True):
        record=json.loads(gzip.decompress((folder/'trace.json.gz').read_bytes()))
        batches=record.pop('batches')
        if header is None:header=record
        assert header==record and [v['start'] for v in batches]==[start,start+2]
        assert all(len(v['rows'])==8 for v in batches)
        times=json.loads((folder/'time.json').read_bytes())
        assert len(times)==2 and all(len(x)==4 for x in times)
        data.extend(batches);timings.extend(times)
    def encode(obj):return (json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    return {'trace.json.gz':gzip.compress(encode(dict(header,batches=data)),mtime=0),'time.json':encode(timings)}


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('parts',type=Path,nargs=4)
    args=cli.parse_args();result=combine(args.parts)
    args.out.mkdir(parents=True,exist_ok=False)
    for name,raw in result.items():(args.out/name).write_bytes(raw)
