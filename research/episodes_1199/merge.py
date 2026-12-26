"""Reassemble independently evaluated axes without re-running a network."""
import argparse
import gzip
import json
from pathlib import Path


def combine(left, right):
    blocks = []
    times = []
    for axis, folder in enumerate((left, right)):
        block = json.loads(gzip.decompress((folder/'trace.json.gz').read_bytes()))
        clock = json.loads((folder/'time.json').read_bytes())
        assert len(block['cases']) == len(clock) == 1
        assert block['cases'][0]['world']['axis'] == axis
        assert set(clock[0]) == set(block['cases'][0]['results']) == {a[0] for a in block['arms']}
        blocks.append(block)
        times.extend(clock)
    x, y = blocks
    assert x.keys() == y.keys() and all(x[k] == y[k] for k in x if k != 'cases')
    a, b = (block['cases'][0]['world'] for block in blocks)
    assert all(a[k] == b[k] for k in ('seed', 'teach', 'test', 'rule'))
    x['cases'].extend(y['cases'])
    def encode(data):
        return (json.dumps(data, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n').encode()
    return {'trace.json.gz': gzip.compress(encode(x), mtime=0), 'time.json': encode(times)}


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('out', 'axis0', 'axis1'):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    records = combine(args.axis0, args.axis1)
    args.out.mkdir(exist_ok=False)
    for name, raw in records.items():
        (args.out/name).write_bytes(raw)
