"""Audit the learned behavior router without lexical-fallback credit."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_layer24_opening_window import (
    MODEL, AutoTokenizer, digest, load_full_streamed, store_json, torch,
)
from spora.research_behavior_adapter import behavior_category
from spora.research_behavior_router import BehaviorRouter, LABELS, routing_metrics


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
    outputs = []
    for example in payload['examples']:
        learned = router.route(embedding, tokenizer, example['text'])
        fallback = behavior_category(example['text'])
        outputs.append(learned)
        rows.append({
            'text': example['text'],
            'expected': example['expected'],
            'learned': learned,
            'fallback': fallback,
        })
    metrics = routing_metrics(
        outputs,
        [row['expected'] for row in rows],
    )
    for miss in metrics['misses']:
        miss['text'] = rows[miss['index']]['text']
    report = {
        'learned': metrics,
        'threshold': router.threshold,
        'margin': router.margin,
        'thresholds': dict(zip(LABELS, router.thresholds, strict=True)),
        'margins': dict(zip(LABELS, router.margins, strict=True)),
        'rows': rows,
        'seconds': perf_counter() - started,
        'sources': {
            str(path): digest(path) for path in (args.router, args.test)
        },
    }
    store_json(args.output / 'result.json', report)
    print({
        'learned': f"{metrics['passed']}/{metrics['total']}",
        'false_activation_rate': metrics['false_activation_rate'],
        'special_recall': metrics['special_recall'],
    }, flush=True)
    if metrics['misses']:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('router', type=Path)
    parser.add_argument('test', type=Path)
    parser.add_argument('output', type=Path)
    main(parser.parse_args())
