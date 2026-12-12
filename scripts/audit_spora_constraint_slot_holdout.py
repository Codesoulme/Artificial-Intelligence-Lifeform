"""Audit factorized constraint routers on an independent paraphrase set."""

import argparse
import json
from pathlib import Path
import time

import torch
from transformers import AutoTokenizer

from scripts.audit_spora_layer24_opening_window import MODEL, digest, load_full_streamed
from spora.research_constraint_slot_router import (
    ACTION_LABELS,
    FAMILY_LABELS,
    SlotRouter,
    reconcile_action,
    reconcile_family,
)
from spora.research_constraint_parser import looks_like_constraint_edit


def main(args):
    data = json.loads(args.data.read_text(encoding='utf-8'))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    embedding = base.get_input_embeddings().weight.detach()
    action = SlotRouter.load(args.router_dir / 'action.pt', ACTION_LABELS)
    family = SlotRouter.load(args.router_dir / 'family.pt', FAMILY_LABELS)
    rows = []
    for example in data['examples']:
        if looks_like_constraint_edit(example['text']):
            action_value = reconcile_action(
                example['text'],
                action.route(embedding, tokenizer, example['text']) or 'general',
            )
            family_value = reconcile_family(
                example['text'],
                family.route(embedding, tokenizer, example['text']) or 'general',
            )
        else:
            action_value = family_value = 'general'
        rows.append({
            **example,
            'predicted_action': action_value,
            'predicted_family': family_value,
            'action_exact': action_value == example['action'],
            'family_exact': family_value == example['family'],
            'operation_exact': (
                action_value == example['action']
                and family_value == example['family']
            ),
        })
    general = [row for row in rows if row['action'] == 'general']
    result = {
        'cases': len(rows),
        'action_exact': sum(row['action_exact'] for row in rows),
        'family_exact': sum(row['family_exact'] for row in rows),
        'operation_exact': sum(row['operation_exact'] for row in rows),
        'general_false_activation': sum(
            row['predicted_action'] != 'general' or row['predicted_family'] != 'general'
            for row in general
        ),
        'router_dir': str(args.router_dir),
        'router_sha256': {
            name: digest(args.router_dir / name)
            for name in ('action.pt', 'family.pt')
        },
        'rows': rows,
        'seconds': time.perf_counter(),
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({
        key: result[key]
        for key in ('action_exact', 'family_exact', 'operation_exact', 'general_false_activation', 'cases')
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('router_dir', type=Path)
    parser.add_argument('output', type=Path)
    main(parser.parse_args())
