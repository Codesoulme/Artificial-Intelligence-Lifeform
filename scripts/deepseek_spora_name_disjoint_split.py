"""Create a name-disjoint research split from local CLUENER training data.

Previously trained models may already have seen these rows: this manifest is
only a partition for future experiments, not an untouched benchmark.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import pyarrow.parquet as parquet

from scripts.deepseek_cluener_locator_train import TRAIN, TRAIN_SHA
from scripts.deepseek_cluener_span_audit import labeled_names
from scripts.open_base_baseline import sha

OUT = ROOT / 'runs/deepseek-spora-name-disjoint-split-20261116.json'
SALT = 'spora-name-split-v1:'


def assignment(value, prefix):
    digest = hashlib.sha256((SALT + prefix + value).encode('utf-8')).digest()
    bucket = int.from_bytes(digest[:8], 'big') % 10
    return 'train' if bucket < 8 else 'calibration' if bucket == 8 else 'evaluation'


def make_split(source):
    partitions = {'train': [], 'calibration': [], 'evaluation': []}
    counters = {'duplicate_text': 0, 'mixed_name_partition': 0, 'overlapping_spans': 0,
                'invalid_text': 0}
    seen = set()
    name_partitions = {}
    for index, row in enumerate(source):
        text = row.get('text')
        if not isinstance(text, str) or not text or len(text) > 256:
            counters['invalid_text'] += 1
            continue
        digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
        if digest in seen:
            counters['duplicate_text'] += 1
            continue
        seen.add(digest)
        spans = labeled_names(row)
        if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
            counters['overlapping_spans'] += 1
            continue
        names = {text[left:right] for left, right in spans}
        memberships = {assignment(name, 'name:') for name in names}
        if len(memberships) > 1:
            counters['mixed_name_partition'] += 1
            continue
        part = next(iter(memberships)) if memberships else assignment(digest, 'no-name:')
        for name in names:
            previous = name_partitions.setdefault(name, part)
            if previous != part:
                raise AssertionError('Name crossed partitions')
        partitions[part].append({'source_index': index, 'text_sha256': digest,
                                 'name_count': len(names), 'span_count': len(spans)})
    return partitions, counters, {part: sum(p == part for p in name_partitions.values())
                                   for part in partitions}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    before = sha(TRAIN)
    if before != TRAIN_SHA:
        raise ValueError('Training data provenance mismatch')
    rows = parquet.read_table(TRAIN).to_pylist()
    partitions, counters, names = make_split(rows)
    if sha(TRAIN) != before:
        raise ValueError('Source changed')
    summary = {part: {'rows': len(items), 'unique_names': names[part],
                      'no_name': sum(item['span_count'] == 0 for item in items),
                      'single_span': sum(item['span_count'] == 1 for item in items),
                      'multiple_spans': sum(item['span_count'] > 1 for item in items)}
               for part, items in partitions.items()}
    result = {'source_sha256': before, 'source_rows': len(rows), 'split_version': SALT,
              'summary': summary, 'excluded': counters, 'partitions': partitions,
              'limitations': ['Only identical labeled surface names are kept in one partition; aliases and near names may cross.',
                              'No-name rows can contain unlabeled names or references.',
                              'Prior project experiments and pretrained base may have seen these public examples.',
                              'Newswire is not representative of natural dialogue or online writing.',
                              'No source text is redistributed; underlying news rights are not independently verified.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'summary': summary, 'excluded': counters}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
