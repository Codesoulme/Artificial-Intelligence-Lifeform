"""Stream two large 2048x2048 JSON matrices into a compact binary artifact."""
import hashlib
import json
import re
import struct
import sys
from pathlib import Path

NUMBER = re.compile(r'[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?')
DIM = 2048
COUNT = DIM * DIM


def extract(source, output):
    temp = {layer: output.with_suffix(f'.{layer}.tmp') for layer in ('6', '12')}
    handles = {}
    counts = {'6': 0, '12': 0}
    current = None
    with source.open('r', encoding='utf-8') as stream:
        for line in stream:
            stripped = line.strip()
            if current is None:
                if stripped.startswith('"weight"'):
                    current = '6' if counts['6'] == 0 else '12'
                    handles[current] = temp[current].open('wb')
                continue
            values = NUMBER.findall(line)
            if values:
                remaining = COUNT - counts[current]
                values = values[:remaining]
                handles[current].write(struct.pack('<' + 'f' * len(values), *(float(value) for value in values)))
                counts[current] += len(values)
            if counts[current] == COUNT:
                handles[current].close()
                current = None
    if current is not None:
        handles[current].close()
    if counts != {'6': COUNT, '12': COUNT}:
        raise ValueError(f'Unexpected matrix counts: {counts}')
    with output.open('wb') as stream:
        stream.write(b'SPB1')
        stream.write(struct.pack('<IIII', DIM, DIM, DIM, DIM))
        for layer in ('6', '12'):
            with temp[layer].open('rb') as source_stream:
                while block := source_stream.read(1024 * 1024):
                    stream.write(block)
    for path in temp.values():
        path.unlink(missing_ok=True)
    return {'format': 'spora-query-key-bridge-v1', 'layers': {'6': [DIM, DIM], '12': [DIM, DIM]},
            'sha256': hashlib.sha256(output.read_bytes()).hexdigest(), 'bytes': output.stat().st_size}


if __name__ == '__main__':
    source, output, report = map(Path, sys.argv[1:])
    metadata = extract(source, output)
    report.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(metadata))
