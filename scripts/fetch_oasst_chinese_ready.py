"""Fetch the pinned OASST ready message export for a bounded Chinese audit."""
import gzip
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = 'OpenAssistant/oasst1'
REVISION = 'fdf72ae0827c1cda404aff25b6603abec9e3399b'
FILE = '2023-04-12_oasst_ready.messages.jsonl.gz'
EXPECTED_BYTES = 34196309
OUTPUT = ROOT / 'runs/oasst1-chinese-audit-v1'


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    url = f'https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{FILE}'
    req = urllib.request.Request(url, headers={'User-Agent': 'SPORA-research/1.0'})
    OUTPUT.mkdir(parents=True)
    target = OUTPUT / FILE
    digest = hashlib.sha256()
    total = 0
    with urllib.request.urlopen(req, timeout=60) as source, target.open('xb') as sink:
        while block := source.read(1024 * 1024):
            total += len(block)
            if total > EXPECTED_BYTES:
                raise ValueError('Pinned file exceeded expected size')
            digest.update(block)
            sink.write(block)
    if total != EXPECTED_BYTES:
        raise ValueError(f'Expected {EXPECTED_BYTES}, got {total}')
    provenance = dict(repository=REPOSITORY, revision=REVISION, file=FILE,
                      sha256=digest.hexdigest(), bytes=total,
                      license='Apache-2.0 as declared by the dataset card.',
                      scope='Ready export only; local filtering will remove identifiers and metadata from training rows.')
    (OUTPUT / 'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(provenance, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
