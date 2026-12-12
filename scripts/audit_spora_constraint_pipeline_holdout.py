"""Audit parser-first plus gated neural fallback on independent paraphrases."""

import argparse
import copy
import json
from pathlib import Path
import re

from transformers import AutoTokenizer

from scripts.audit_spora_layer24_opening_window import MODEL, load_full_streamed
from spora.research_constraint_parser import apply_constraint_edits, looks_like_constraint_edit
from spora.research_constraint_slot_router import (
    ACTION_LABELS,
    FAMILY_LABELS,
    SlotRouter,
    apply_slot_edit,
    reconcile_action,
    reconcile_family,
)
from spora.research_constraint_state import ConstraintState
from spora.research_constraint_family_tagger import FamilyTaggerRuntime


def initial_state(text, action, family):
    state = ConstraintState()
    if action not in ('amend', 'revoke'):
        return state
    family_name = {
        'numbered': 'numbered_items',
        'forbidden': 'forbidden_word',
        'contains': 'contains_phrase',
        'ends': 'ends_with',
    }.get(family, family)
    if family_name in ('numbered_items', 'max_chars'):
        from spora.research_constraint_parser import number_value
        numbers = [
            number_value(value)
            for value in re.findall(r'[一二两三四五六七八九十百\d]+', text)
        ]
        numbers = [value for value in numbers if value is not None]
        value = (
            numbers[0] if len(numbers) > 1
            else (3 if family_name == 'numbered_items' else 100)
        )
    else:
        values = re.findall(r'[“"]([^”"]+)[”"]', text)
        value = values[0] if values else {
            'contains_phrase': '旧短语',
            'ends_with': '旧结尾',
            'forbidden_word': '旧词',
            'no_punctuation': True,
        }.get(family_name)
    if value is not None:
        state.add(family_name, value)
    return state


def main(args):
    data = json.loads(args.data.read_text(encoding='utf-8'))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    embedding = base.get_input_embeddings().weight.detach()
    action_router = SlotRouter.load(args.router_dir / 'action.pt', ACTION_LABELS)
    family_router = SlotRouter.load(args.router_dir / 'family.pt', FAMILY_LABELS)
    family_tagger = FamilyTaggerRuntime.load(args.family_tagger) if args.family_tagger is not None else None
    rows = []
    for example in data['examples']:
        initial = initial_state(example['text'], example['action'], example['family'])
        expected = copy.deepcopy(initial)
        if example['action'] != 'general':
            if not apply_slot_edit(
                example['text'], expected, example['action'], example['family'],
            ):
                expected = None
        actual = copy.deepcopy(initial)
        parsed = apply_constraint_edits(example['text'], actual)
        routed_action = routed_family = None
        if not parsed and (
            looks_like_constraint_edit(example['text']) or family_tagger is not None
        ):
            routed_action = reconcile_action(
                example['text'],
                action_router.route(embedding, tokenizer, example['text']) or 'general',
            )
            if family_tagger is not None:
                spans = family_tagger.predict_families(embedding, tokenizer, example['text'])
                tagger_family = spans[0][0] if spans else 'general'
                routed_family = reconcile_family(example['text'], tagger_family)
            else:
                routed_family = reconcile_family(
                    example['text'],
                    family_router.route(embedding, tokenizer, example['text']) or 'general',
                )
            if routed_action != 'general' and routed_family != 'general':
                apply_slot_edit(example['text'], actual, routed_action, routed_family)
        exact = expected is not None and actual.canonical() == expected.canonical()
        rows.append({
            **example,
            'parsed': parsed,
            'routed_action': routed_action,
            'routed_family': routed_family,
            'actual_state': actual.canonical(),
            'expected_state': expected.canonical() if expected is not None else None,
            'exact': exact,
        })
    result = {
        'cases': len(rows),
        'exact': sum(row['exact'] for row in rows),
        'parser_changed': sum(row['parsed'] for row in rows),
        'neural_used': sum(row['routed_action'] is not None for row in rows),
        'general_false': sum(
            row['action'] == 'general'
            and row['actual_state'] != {'active': [], 'revoked': []}
            for row in rows
        ),
        'rows': rows,
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: result[key] for key in (
        'exact', 'cases', 'parser_changed', 'neural_used', 'general_false',
    )}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('router_dir', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--family-tagger', type=Path)
    main(parser.parse_args())
