"""Fetch only the pinned MagicData Chinese transcript files for local audit."""
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REVISION = '156a68949f65c084ea04710825d21dbdb4ae6519'
REPOSITORY = 'MagicDataTech/multi-stream-spontaneous-conversation-training-datasets_chinese'
API = f'https://huggingface.co/api/datasets/{REPOSITORY}/tree/{REVISION}?recursive=true&expand=false'
BASE = f'https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}'
OUTPUT = ROOT / 'runs/magicdata-transcript-audit-v1'


def get(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'SPORA-research/1.0'})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    listing_bytes = get(API)
    listing = json.loads(listing_bytes)
    files = sorted((row for row in listing if row.get('type') == 'file'
                    and row.get('path', '').startswith('TXT/')
                    and row.get('path', '').endswith('.txt')),
                   key=lambda row: row['path'])
    if not files or len(files) > 100:
        raise ValueError('Unexpected transcript file count')
    expected_total = sum(int(row.get('size', 0)) for row in files)
    if expected_total > 2 * 1024 * 1024:
        raise ValueError('Transcript text exceeds audit bound')
    OUTPUT.mkdir(parents=True)
    records = []
    for item in files:
        path = item['path']
        payload = get(f'{BASE}/{path}')
        if len(payload) != item['size']:
            raise ValueError('File size mismatch: ' + path)
        destination = OUTPUT / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        records.append(dict(path=path, bytes=len(payload),
                            sha256=hashlib.sha256(payload).hexdigest()))
    manifest = dict(repository=REPOSITORY, revision=REVISION,
                    source_card='https://huggingface.co/datasets/' + REPOSITORY,
                    declared_license='Apache-2.0', usage='Academic research only; no commercial use.',
                    scope='TXT annotations only; no WAV audio fetched.',
                    listing_sha256=hashlib.sha256(listing_bytes).hexdigest(),
                    files=records, total_bytes=sum(row['bytes'] for row in records))
    (OUTPUT / 'provenance.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(files=len(records), total_bytes=manifest['total_bytes'])), flush=True)


if __name__ == '__main__':
    main()
