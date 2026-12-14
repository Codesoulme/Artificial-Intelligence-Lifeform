"""Fetch one pinned Chinese Wikipedia shard for a bounded language audit."""
import gzip
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = 'ffatty/plaintext-wikipedia-full-chinese'
REVISION = 'a5ef07b8bcb8ada92058083b72dfb71c8033ef4b'
SHARD = 'data/zhwiki_01_of_10.txt.gz'
EXPECTED_BYTES = 178178205
OUTPUT = ROOT / 'runs/wikipedia-chinese-audit-v1'


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    url = f'https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{SHARD}'
    request = urllib.request.Request(url, headers={'User-Agent': 'SPORA-research/1.0'})
    OUTPUT.mkdir(parents=True)
    target = OUTPUT / Path(SHARD).name
    digest = hashlib.sha256()
    total = 0
    with urllib.request.urlopen(request, timeout=60) as source, target.open('xb') as sink:
        while block := source.read(1024 * 1024):
            total += len(block)
            if total > EXPECTED_BYTES:
                raise ValueError('Shard exceeded pinned size')
            digest.update(block)
            sink.write(block)
    if total != EXPECTED_BYTES:
        raise ValueError(f'Expected {EXPECTED_BYTES} bytes, received {total}')
    manifest_url = f'https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/data/build-manifest.json'
    manifest_request = urllib.request.Request(manifest_url, headers={'User-Agent': 'SPORA-research/1.0'})
    with urllib.request.urlopen(manifest_request, timeout=30) as response:
        build_manifest = json.loads(response.read())
    if build_manifest.get('complete') is not True or build_manifest.get('published_shards') != 10:
        raise ValueError('Pinned source is not complete')
    provenance = dict(repository=REPOSITORY, revision=REVISION,
                      source_card=f'https://huggingface.co/datasets/{REPOSITORY}',
                      source_license='CC BY-SA 4.0 for Wikipedia content; follow attribution and share-alike terms.',
                      source=SHARD, bytes=total, sha256=digest.hexdigest(),
                      build_manifest=build_manifest, scope='One shard only for local audit; no training performed.')
    (OUTPUT / 'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(bytes=total, sha256=digest.hexdigest(), complete=True)), flush=True)


if __name__ == '__main__':
    main()
