"""Audit learned behavior routing and lexical fallback on held-out prompts."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_layer24_opening_window import (
    MODEL, AutoTokenizer, digest, load_full_streamed, store_json, torch,
)
from spora.research_behavior_adapter import behavior_category
from spora.research_behavior_router import BehaviorRouter


def expected_label(value):
    return None if value == 'general' else value


def score(rows, field):
    misses = [
        {
            'text': row['text'],
            'expected': row['expected'],
            'actual': row[field],
        }
        for row in rows
        if row[field] != expected_label(row['expected'])
    ]
    return {
        'passed': len(rows) - len(misses),
        'total': len(rows),
        'misses': misses,
    }


def main(args):
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    router = BehaviorRouter.load(args.router)
    model_digest = digest(MODEL / 'model.safetensors')
    if router.embedding_sha256 != model_digest:
        raise ValueError('Behavior router embedding does not match this model')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(stage_output_projection=True)
    embedding = model.get_input_embeddings().weight.detach()
    payload = json.loads(args.test.read_text(encoding='utf-8'))
    rows = []
    for example in payload['examples']:
        learned = router.route(embedding, tokenizer, example['text'])
        fallback = behavior_category(example['text'])
        final = learned if learned is not None else fallback
        rows.append({
            'text': example['text'],
            'expected': example['expected'],
            'learned': learned,
            'fallback': fallback,
            'final': final,
        })
    report = {
        'learned': score(rows, 'learned'),
        'final': score(rows, 'final'),
        'threshold': router.threshold,
        'margin': router.margin,
        'rows': rows,
        'seconds': perf_counter() - started,
        'sources': {
            str(path): digest(path) for path in (args.router, args.test)
        },
    }
    store_json(args.output / 'result.json', report)
    print({'learned': report['learned']['passed'], 'final': report['final']['passed'],
           'total': len(rows)}, flush=True)
    if report['final']['passed'] != len(rows):
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('router', type=Path)
    parser.add_argument('test', type=Path)
    parser.add_argument('output', type=Path)
    main(parser.parse_args())
