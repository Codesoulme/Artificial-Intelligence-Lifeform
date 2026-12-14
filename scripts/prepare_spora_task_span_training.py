"""Sample genuine task-slot spans from pinned RiSAWOZ training dialogues."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile

from audit_spora_risawoz_updates import SOURCE_HASHES, inspect
from prepare_spora_write_review_rows import review_rows


TRAIN_MEMBER = 'source-data/all_train10000.json'


def prefix(row):
    return tuple((turn['role'], turn['text']) for turn in row['visible'])


def sample_fields(rows, limit):
    rng = Random(11427)
    by_field = defaultdict(deque)
    rng.shuffle(rows)
    for row in rows:
        by_field[row['field']].append(row)
    seen_dialogues = set()
    chosen = []
    while any(by_field.values()) and len(chosen) < limit:
        for queue in by_field.values():
            while queue and queue[0]['dialogue'] in seen_dialogues:
                queue.popleft()
            if queue and len(chosen) < limit:
                row = queue.popleft()
                seen_dialogues.add(row['dialogue'])
                chosen.append(row)
    rng.shuffle(chosen)
    return chosen


def main(source, splits, holdout, output, limit):
    fingerprints = sha256(source.read_bytes()).hexdigest(), sha256(splits.read_bytes()).hexdigest()
    if fingerprints != (SOURCE_HASHES[0], SOURCE_HASHES[2]) or limit < 1:
        raise ValueError('Expected pinned official archive and split manifest, plus a positive sample size')
    ids = json.loads(splits.read_text(encoding='utf-8'))
    with ZipFile(source) as bundle, bundle.open(TRAIN_MEMBER) as stream:
        dialogues = json.load(stream)
    index = {dialogue['dialogue_id']: dialogue['dialogue'] for dialogue in dialogues}
    if (len(index) != len(dialogues) or set(index) != set(ids['all_train10000.json'])
            or set(index) & (set(ids['all_dev600.json']) | set(ids['all_test600_new.json']))):
        raise ValueError('Overlap or inconsistent dialogue IDs in the pinned archive')
    held = [json.loads(line) for line in holdout.read_text(encoding='utf-8').splitlines()]
    if not {row['dialogue'] for row in held} <= set(ids['all_dev600.json']):
        raise ValueError('Holdout includes dialogue IDs outside development')
    held_prefixes = {prefix(row) for row in held}
    audited = inspect(dialogues, {})['rows']
    aligned = list(review_rows(index, audited))
    eligible = [row for row in aligned if prefix(row) not in held_prefixes]
    rows = sample_fields(eligible, limit)
    if len(rows) != limit:
        raise ValueError('Insufficient eligible distinct training dialogues')
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'spans.jsonl').open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    summary = dict(training_dialogues=len(index), audited=len(aligned), duplicate_prefixes=len(aligned) - len(eligible),
                   selected=len(rows), held_rows=len(held), fields=dict(Counter(row['field'] for row in rows)),
                   source_sha256=fingerprints[0], split_sha256=fingerprints[1],
                   held_sha256=sha256(holdout.read_bytes()).hexdigest())
    with (output / 'manifest.json').open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(f'Selected {len(rows)} distinct training dialogues from {len(aligned)} candidate spans.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'splits', 'holdout', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--limit', type=int, default=192)
    args = parser.parse_args()
    main(args.source, args.splits, args.holdout, args.output, args.limit)
