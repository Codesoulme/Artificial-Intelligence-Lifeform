"""Build a persisted provenance memory from protected model embeddings."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

from safetensors import safe_open
from transformers import AutoTokenizer

from spora.provenance import FACTS
from spora.provenance_memory import ProvenanceMemory


DEFAULT_MODEL = ROOT / 'runs/open-base-deepseek-r1-1.5b-ad9f0ae'


def file_sha(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run(args):
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=False,
    )
    with safe_open(
        str(args.model / 'model.safetensors'),
        framework='pt',
        device='cpu',
    ) as reader:
        embedding = reader.get_tensor('model.embed_tokens.weight')
    memory = ProvenanceMemory(embedding, tokenizer)
    output = Path(args.output)
    memory.save(output)
    restored = ProvenanceMemory.load(output, embedding, tokenizer)
    rows = []
    for fact in FACTS:
        text = restored.read(fact['id'])
        rows.append({
            'id': fact['id'],
            'exact': text == fact['text'],
            'text': text,
        })
    if not all(row['exact'] for row in rows):
        raise ValueError('Persisted provenance memory did not round-trip')
    result = {
        'format': 'spora-provenance-memory-build-v1',
        'memory': str(output),
        'memory_sha256': file_sha(output),
        'source_sha256': memory.source_sha256(),
        'facts': rows,
    }
    (output.parent / 'build.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'memory': str(output),
        'facts_exact': sum(row['exact'] for row in rows),
        'facts': len(rows),
    }))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        '--output',
        type=Path,
        default=ROOT / 'runs/research/deepseek-provenance-memory-v1/provenance-memory.pt',
    )
    run(parser.parse_args())
