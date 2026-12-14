"""Evaluate global and self-state semantic directions on external review data."""

import argparse
import json
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.evaluate_candidate_semantic_ranker import (
    choice_events,
    embed_candidates,
    evaluate,
    load_events,
)
from spora.candidate_preference import preference_pairs
from spora.candidate_semantic import prototype_direction
from spora.numeric_policy import configure_cuda_reduction_precision


BASE = ROOT / 'runs/open-base-deepseek-r1-1.5b-ad9f0ae'


def direction_from_pairs(pairs, embeddings):
    chosen = torch.stack([
        embeddings[pair['experience_id']][pair['selected_index']]
        for pair in pairs
    ])
    rejected = torch.stack([
        embeddings[pair['experience_id']][pair['rejected_index']]
        for pair in pairs
    ])
    return prototype_direction(chosen, rejected)


def run(args):
    configure_cuda_reduction_precision()
    started = time.perf_counter()
    review = json.loads(args.review.read_text(encoding='utf-8'))
    categories = review['categories']
    train_events = (
        load_events(args.train_events)
        + load_events(args.dev_events)
    )
    external_events = load_events(args.external_events)
    train_pairs = [
        pair
        for pair in preference_pairs(train_events)
        if pair.get('material')
    ]
    self_pairs = [
        pair for pair in train_pairs
        if categories.get(pair['experience_id']) == 'self_state'
    ]
    if not self_pairs:
        raise ValueError('No self-state material pairs')
    tokenizer = AutoTokenizer.from_pretrained(
        BASE,
        local_files_only=True,
        trust_remote_code=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.float16,
        attn_implementation='sdpa',
    ).to('cuda').eval()
    model.requires_grad_(False)
    embeddings = {}
    for split, events in (('train', train_events), ('external', external_events)):
        for row in choice_events(events):
            embeddings[row['experience_id']] = embed_candidates(
                model,
                tokenizer,
                row['question'],
                row['candidates'],
            )
            print(json.dumps({
                'split': split,
                'experience_id': row['experience_id'],
            }), flush=True)
    external_rows = choice_events(external_events)
    global_direction = direction_from_pairs(train_pairs, embeddings)
    self_direction = direction_from_pairs(self_pairs, embeddings)
    result = {
        'format': 'spora-self-state-external-semantic-eval-v1',
        'train_events': len(choice_events(train_events)),
        'train_material_pairs': len(train_pairs),
        'train_self_state_pairs': len(self_pairs),
        'external_events': len(external_rows),
        'global': evaluate(external_rows, embeddings, global_direction),
        'self_state': evaluate(external_rows, embeddings, self_direction),
        'seconds': time.perf_counter() - started,
        'limitations': [
            'Review labels are project-authored, not user preferences.',
            'Candidate quality remains low and selection is relative.',
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'global_accuracy': result['global']['accuracy'],
        'self_state_accuracy': result['self_state']['accuracy'],
        'external_events': result['external_events'],
        'seconds': result['seconds'],
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--train-events',
        type=Path,
        default=ROOT / 'data/spora-candidate-preference-review-train-v1.jsonl',
    )
    parser.add_argument(
        '--dev-events',
        type=Path,
        default=ROOT / 'data/spora-candidate-preference-review-dev-v1.jsonl',
    )
    parser.add_argument(
        '--external-events',
        type=Path,
        default=ROOT / 'data/spora-self-state-reviewed-candidates-v1-20261213.jsonl',
    )
    parser.add_argument(
        '--review',
        type=Path,
        default=ROOT / 'data/spora-candidate-review-v1-20261213.json',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-self-state-external-semantic-eval-v1.json'
        ),
    )
    run(parser.parse_args())
