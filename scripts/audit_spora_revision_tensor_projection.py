"""Audit exact reconstruction of symbolic revision state from neural associations."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_layer24_opening_window import (
    MODEL, AutoTokenizer, digest, frozen_digest, load_full_streamed, load_integrated_runtime, store_json, torch,
)
from spora.language_training import atomic_save
from spora.research_revision_projection import build_projection, encode_phrase, load_projection, save_projection


def score(projection, embedding, tokenizer, roles, holders):
    role_rows = []
    for key, expected in roles.items():
        query = encode_phrase(embedding, tokenizer, key)
        actual, confidence = projection.read_label(projection.role_bank, query)
        role_rows.append({'key': key, 'expected': expected, 'actual': actual,
                          'correct': actual == expected, 'confidence': confidence})
    holder_rows = []
    for key, expected in holders.items():
        query = encode_phrase(embedding, tokenizer, key)
        actual, confidence = projection.read_label(projection.holder_bank, query)
        holder_rows.append({'key': key, 'expected': expected, 'actual': actual,
                            'correct': actual == expected, 'confidence': confidence})
    return {'roles': role_rows, 'holders': holder_rows,
            'roles_correct': sum(row['correct'] for row in role_rows),
            'holders_correct': sum(row['correct'] for row in holder_rows),
            'minimum_confidence': min(row['confidence'] for row in role_rows + holder_rows)}


def main(args):
    started = perf_counter()
    payload = json.loads(args.state.read_text(encoding='utf-8'))
    state = payload['state']
    roles, holders = state['roles'], state['holders']
    sources = {path: digest(path) for path in (
        args.checkpoint, args.state,
        *(MODEL / name for name in ('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json')),
        Path(__file__), Path(__file__).parents[1] / 'spora/research_revision_projection.py',
    )}
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    identity = frozen_digest(runtime.organism, runtime.state)
    embedding = base.get_input_embeddings().weight.detach()
    projection, role_queries, holder_queries = build_projection(embedding, tokenizer, roles, holders)
    path = args.output / 'revision-associations.pt'
    atomic_save({
        'role_keys': projection.role_bank.keys.cpu(),
        'role_values': projection.role_bank.values.cpu(),
        'holder_keys': projection.holder_bank.keys.cpu(),
        'holder_values': projection.holder_bank.values.cpu(),
        'labels': projection.labels,
        'vectors': projection.vectors.cpu(),
    }, path)
    restored = load_projection(path)
    first = score(restored, embedding, tokenizer, roles, holders)

    updated_roles = dict(roles)
    old_key, old_person = next(iter(updated_roles.items()))
    updated_person = next(label for label in projection.labels if label != old_person)
    updated_roles[old_key] = updated_person
    updated, _, _ = build_projection(embedding, tokenizer, updated_roles, holders)
    second = score(updated, embedding, tokenizer, updated_roles, holders)

    if identity != frozen_digest(runtime.organism, runtime.state) or any(
            digest(source) != value for source, value in sources.items()):
        raise ValueError('The individual or an input changed')
    report = {
        'state': state,
        'tensor_reconstruction': first,
        'updated_reconstruction': second,
        'update_key': old_key,
        'update_old_person': old_person,
        'update_new_person': updated_person,
        'tensor_bytes': path.stat().st_size,
        'individual_sha256': identity,
        'sources': {str(source): value for source, value in sources.items()},
        'seconds': perf_counter() - started,
        'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
    }
    store_json(args.output / 'result.json', report)
    print({'base': (first['roles_correct'], len(first['roles']), first['holders_correct'], len(first['holders'])),
           'updated': (second['roles_correct'], len(second['roles']),
                       second['holders_correct'], len(second['holders'])),
           'bytes': report['tensor_bytes']}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('state', type=Path)
    parser.add_argument('output', type=Path)
    main(parser.parse_args())
