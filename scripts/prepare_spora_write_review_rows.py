"""Materialize local RiSAWOZ span candidates for semantic review, without labels."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from audit_spora_risawoz_updates import DATA_MEMBER, SOURCE_HASHES, compact


def prepare(source, audit):
    if sha256(source.read_bytes()).hexdigest() != SOURCE_HASHES[0]:
        raise ValueError('Unexpected source archive')
    manifest = json.loads(audit.read_text(encoding='utf-8'))
    if tuple(manifest['source_sha256']) != SOURCE_HASHES:
        raise ValueError('The audit references another source')
    with ZipFile(source) as archive, archive.open(DATA_MEMBER) as stream:
        dialogues = {dialogue['dialogue_id']: dialogue['dialogue'] for dialogue in json.load(stream)}
    return review_rows(dialogues, manifest['rows'])


def review_rows(dialogues, rows):
    reviewed = set()
    for row in rows:
        key = row['dialogue'], row['turn'], row['field']
        if key in reviewed:
            raise ValueError('Duplicate audit candidate')
        reviewed.add(key)
        turns = dialogues[row['dialogue']]
        by_id = {turn['turn_id']: index for index, turn in enumerate(turns)}
        boundary = by_id[row['turn']]
        origin = by_id[row['old_turn']]
        if origin >= boundary:
            raise ValueError('Candidate does not supersede an earlier turn')
        current = turns[boundary]
        value = compact(current['belief_state']['turn_inform'][row['field']])
        user = compact(current['user_utterance'])
        if user.count(value) != 1:
            raise ValueError('Candidate no longer has a unique literal span')
        visible = []
        for turn in turns[:boundary]:
            visible.append({'role': 'user', 'text': compact(turn['user_utterance'])})
            visible.append({'role': 'assistant', 'text': compact(turn['system_utterance'])})
        visible.append({'role': 'user', 'text': user})
        start = user.index(value)
        yield {**row, 'visible': visible, 'value_span': [start, start + len(value)],
               'span_review': None, 'write_intent_review': None}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'audit', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rows = list(prepare(args.source, args.audit))
    with args.output.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f'Prepared {len(rows)} unlabelled candidates from {len({row["dialogue"] for row in rows})} dialogues')
