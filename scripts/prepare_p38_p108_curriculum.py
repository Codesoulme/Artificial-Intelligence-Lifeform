"""Bind the bounded P108 reviewed-pair artifact to the conversation trainer."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'runs/p108-reviewed-pairs-v1'
AUTHORED = ROOT / 'runs/p35-authored-dialogue-v4'
OUT = ROOT / 'runs/p38-p108-curriculum-v1'
EXPECTED_SOURCE_MANIFEST = '050f7f8e057320e73f642f51b771695261679e16e76f33c1a0bc22df849e5e1e'
EXPECTED_CONTEXT = 'c7da2b8b3ec29d60bed8af14ac1b7b928646bb3d40a938881caa6a00bf2a24a0'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    if sha(SOURCE / 'manifest.json') != EXPECTED_SOURCE_MANIFEST:
        raise ValueError('P108 manifest changed')
    if sha(SOURCE / 'context.jsonl') != EXPECTED_CONTEXT:
        raise ValueError('P108 context artifact changed')
    source_rows = [json.loads(line) for line in (SOURCE / 'context.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(source_rows) != 57 or any(set(row) != {'group', 'mask', 'pair_id', 'tokens'} for row in source_rows):
        raise ValueError('Unexpected P108 context shape')
    if any(len(row['tokens']) != len(row['mask']) or not any(row['mask']) for row in source_rows):
        raise ValueError('Invalid P108 masks')
    OUT.mkdir(parents=True)
    (OUT / 'teacher-tokens.jsonl').write_bytes((SOURCE / 'context.jsonl').read_bytes())
    for name in ('foundations.jsonl', 'foundations-tokens.jsonl'):
        shutil.copyfile(AUTHORED / name, OUT / name)
    manifest = {
        'status': 'prepared_bounded_p108_context_curriculum',
        'source': 'runs/p108-reviewed-pairs-v1/context.jsonl',
        'source_manifest_sha256': EXPECTED_SOURCE_MANIFEST,
        'source_context_sha256': EXPECTED_CONTEXT,
        'tokenizer_sha256': sha(ROOT / 'runs/conversation-data-v5/tokenizer.json'),
        'teacher_rows': len(source_rows),
        'teacher_targets': sum(sum(row['mask']) for row in source_rows),
        'files': {name: sha(OUT / name) for name in ('teacher-tokens.jsonl', 'foundations.jsonl', 'foundations-tokens.jsonl')},
        'scope': 'Bounded replay of the exact P108 context arm. The source review is restricted to a short diagnostic and does not certify the full upstream dialogue corpus.'
    }
    (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
