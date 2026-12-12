"""Export controlled chat outputs into train and held-out distillation sets."""

import argparse
import hashlib
import json
from pathlib import Path
import re


CATEGORY_MAP = {
    'unknown': 'unknown',
    'arithmetic': 'arithmetic',
    'plan': 'plan',
    'time': 'time',
    'role': 'role',
    'item': 'item',
    'style': 'style',
    'explain': 'explain',
    'ambiguity': 'ambiguity',
    'paraphrase': 'paraphrase',
    'order': 'order',
    'absence': 'absence',
}


def scenario_category(name):
    base = name.rsplit('_', 1)[0]
    if base not in CATEGORY_MAP:
        raise ValueError(f'Unknown scenario category: {name}')
    return CATEGORY_MAP[base]


def scenario_variant(name):
    match = re.search(r'_(\d+)$', name)
    if match is None:
        raise ValueError(f'Scenario has no variant suffix: {name}')
    return int(match.group(1))


def export_distillation(parent_path, output_dir, negative_parent_path=None):
    parent = json.loads(parent_path.read_text(encoding='utf-8'))
    rollouts = parent.get('rollouts')
    if not isinstance(rollouts, dict) or not rollouts:
        raise ValueError('Parent result has no rollouts')
    negative_rollouts = (
        json.loads(negative_parent_path.read_text(encoding='utf-8'))['rollouts']
        if negative_parent_path is not None
        else {}
    )
    train_examples = []
    held_scenarios = []
    rejected = 0
    for name, turns in sorted(rollouts.items()):
        if not turns:
            raise ValueError(f'Scenario has no turns: {name}')
        if any(not row.get('passed') for row in turns):
            raise ValueError(f'Cannot distill failed scenario: {name}')
        category = scenario_category(name)
        variant = scenario_variant(name)
        for row in turns:
            if variant < 5:
                negative = next(
                    (
                        candidate for candidate in negative_rollouts.get(name, ())
                        if candidate.get('question') == row['question']
                        and not candidate.get('passed')
                        and candidate.get('answer') != row['answer']
                    ),
                    None,
                )
                if negative is not None:
                    rejected += 1
                train_examples.append({
                    'category': category,
                    'messages': [
                        {'role': 'user', 'content': row['question']},
                        {'role': 'assistant', 'content': row['answer']},
                    ],
                    **(
                        {'rejected_answer': negative['answer']}
                        if negative is not None
                        else {}
                    ),
                })
        if variant == 5:
            held_scenarios.append({
                'name': name,
                'turns': [
                    {
                        key: row[key]
                        for key in ('question', 'required', 'forbidden')
                        if key in row
                    }
                    for row in turns
                ],
            })
    if len(train_examples) != 240:
        raise ValueError(f'Expected 240 train examples, got {len(train_examples)}')
    if len(held_scenarios) != 12:
        raise ValueError(f'Expected 12 held scenarios, got {len(held_scenarios)}')
    output_dir.mkdir(parents=True, exist_ok=False)
    train_path = output_dir / 'behavior-train.json'
    held_path = output_dir / 'heldout.json'
    train_path.write_text(json.dumps({
        'scope': 'Controlled outputs distilled from variants 1-4; validation variant 5 excluded.',
        'source_sha256': hashlib.sha256(parent_path.read_bytes()).hexdigest(),
        'negative_source_sha256': (
            hashlib.sha256(negative_parent_path.read_bytes()).hexdigest()
            if negative_parent_path is not None else None
        ),
        'examples': train_examples,
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    held_path.write_text(json.dumps({
        'scope': 'Distillation validation split from variant 5; never included in training.',
        'scenarios': held_scenarios,
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    manifest = {
        'format': 'spora-control-distillation-v1',
        'source_parent': str(parent_path),
        'source_sha256': hashlib.sha256(parent_path.read_bytes()).hexdigest(),
        'train_examples': len(train_examples),
        'rejected_examples': rejected,
        'held_scenarios': len(held_scenarios),
        'held_turns': sum(len(row['turns']) for row in held_scenarios),
        'train_sha256': hashlib.sha256(train_path.read_bytes()).hexdigest(),
        'heldout_sha256': hashlib.sha256(held_path.read_bytes()).hexdigest(),
    }
    (output_dir / 'manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--negative-parent', type=Path)
    options = parser.parse_args()
    if options.output.exists():
        raise FileExistsError('Preserve the previous distillation export')
    print(json.dumps(
        export_distillation(
            options.parent,
            options.output,
            options.negative_parent,
        ),
        ensure_ascii=False,
    ), flush=True)
