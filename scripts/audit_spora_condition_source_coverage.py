"""Inventory condition-related source sentences without turning cue words into labels."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile


CUES = {
    'approval': re.compile(r'获批|获准|批准|准许|核准|同意|认可'),
    'denial': re.compile(r'被拒|拒绝|驳回|不予|没通过|未通过|不能办理'),
    'retraction': re.compile(r'撤回|撤销|作废|注销|废除|收回许可'),
    'recheck': re.compile(r'重新核实|重新审核|尚未确认|未核实|还没确认|等待确认|需要确认'),
}


def crosswoz(path, split):
    with ZipFile(path) as archive:
        data = json.loads(archive.read(f'{split}.json'))
    for key, conversation in data.items():
        for i, message in enumerate(conversation['messages']):
            yield f'{key}/{i}', message['content'], message['role']


def ocnli(path):
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            yield row['prem_id'], row['sentence1'], row.get('genre', '')


def durecdial(path, split):
    with ZipFile(path) as archive, archive.open(f'data/zh_{split}.txt') as handle:
        for number, line in enumerate(handle):
            example = json.loads(line.decode('utf-8-sig'))
            for i, entry in enumerate(example['conversation']):
                text = re.sub(r'^\s*\[\d+\]\s*', '', entry)
                yield f'{number}/{i}', ''.join(text.split()), 'dialogue'


def inventory(rows):
    seen = set()
    matching = {key: [] for key in CUES}
    for reference, text, kind in rows:
        if text in seen:
            continue
        seen.add(text)
        for key, pattern in CUES.items():
            if pattern.search(text):
                matching[key].append({'reference': reference, 'text': text, 'kind': kind})
    sample = {key: sorted(values, key=lambda row: sha256(row['text'].encode()).digest())[:6]
              for key, values in matching.items()}
    return {'unique_texts': len(seen), 'hits': {key: len(values) for key, values in matching.items()},
            'samples': sample}


def main(root, destination):
    cross_root = root / 'crosswoz-df82c9f'
    ocnli_root = root / 'ocnli-source-v1'
    durec_path = root / 'durecdial-source-20261127-v1/data.zip'
    manifest = json.loads((ocnli_root / 'source.json').read_text(encoding='utf-8'))
    durec_meta = json.loads(durec_path.with_name('inventory.json').read_text(encoding='utf-8'))
    groups = {}
    files = {}
    for split in ('train', 'val', 'test'):
        path = cross_root / f'{split}.json.zip'
        files[str(path)] = sha256(path.read_bytes()).hexdigest()
        groups[f'CrossWOZ/{split}'] = inventory(crosswoz(path, split))
    for split in ('train.3k', 'dev'):
        path = ocnli_root / f'{split}.json'
        digest = sha256(path.read_bytes()).hexdigest()
        if manifest['files'][path.name]['sha256'] != digest:
            raise ValueError('The known OCNLI file changed')
        files[str(path)] = digest
        groups[f'OCNLI/{split}'] = inventory(ocnli(path))
    digest = sha256(durec_path.read_bytes()).hexdigest()
    if durec_meta['zip_sha256'] != digest:
        raise ValueError('The known DuRecDial archive changed')
    files[str(durec_path)] = digest
    for split in ('train', 'dev', 'test'):
        groups[f'DuRecDial/{split}'] = inventory(durecdial(durec_path, split))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x', encoding='utf-8') as stream:
        json.dump({'sources': files, 'patterns': {key: value.pattern for key, value in CUES.items()},
                   'inventory': groups}, stream, ensure_ascii=False, indent=2)
    for key, group in groups.items():
        print(key, group['unique_texts'], group['hits'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    main(args.root, args.destination)
