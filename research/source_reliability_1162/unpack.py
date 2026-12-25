"""Expand one published T1162 history into a fresh directory."""
import argparse
import gzip
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('seed', type=int, choices=range(116202, 116213))
parser.add_argument('dest', type=Path)
args = parser.parse_args()
seed = str(args.seed)
archive = Path(__file__).resolve().parent / 'results' / f'run-{seed}.json.gz'
with gzip.open(archive, 'rt', encoding='utf8') as stream:
    records = json.load(stream)
paths = ['report.json'] + [f'{seed}/{part}.json' for part in
                           ('before.input', 'after.input', 'before', 'after', 'snapshot')]
if set(records) != set(paths):
    raise ValueError('unexpected record layout')
args.dest.mkdir(parents=True, exist_ok=False)
(args.dest / seed).mkdir()
for name in paths:
    with (args.dest / name).open('x', encoding='utf8') as stream:
        json.dump(records[name], stream, sort_keys=True, separators=(',', ':'), allow_nan=False)
