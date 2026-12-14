"""Export verified tool contexts and answers for renderer training."""

import argparse
import hashlib
import json
from pathlib import Path

from spora.verified_task_protocol import (
    execute_verified_task,
    verified_task_context,
)


CATEGORIES = {'arithmetic', 'plan', 'explain', 'order'}


def scenario_parts(name):
    category, variant = name.rsplit('_', 1)
    if category not in CATEGORIES or not variant.isdigit():
        raise ValueError(f'Unsupported renderer scenario: {name}')
    return category, int(variant)


def renderer_prompt(question, result):
    return (
        f'{question}\n\n'
        '[VERIFIED_TOOL_RESULT]\n'
        f'{verified_task_context(question, result)}'
    )


def export_renderer(parent_path, output_dir):
    parent = json.loads(parent_path.read_text(encoding='utf-8'))
    rollouts = parent.get('rollouts')
    if not isinstance(rollouts, dict):
        raise ValueError('Parent result has no rollouts')
    training = []
    heldout = []
    for name, rows in sorted(rollouts.items()):
        try:
            category, variant = scenario_parts(name)
        except ValueError:
            continue
        if any(not row.get('passed') for row in rows):
            raise ValueError(f'Cannot train renderer from failed scenario: {name}')
        hold_turns = []
        for row in rows:
            result = execute_verified_task(row['question'])
            if result is None:
                raise ValueError(f'No verified tool result for renderer row: {name}')
            prompt = renderer_prompt(row['question'], result)
            if variant < 5:
                training.append({
                    'category': category,
                    'messages': [
                        {'role': 'user', 'content': prompt},
                        {'role': 'assistant', 'content': result.answer},
                    ],
                    'verified_result': result.as_dict(),
                })
            else:
                hold_turns.append({
                    'question': row['question'],
                    'verified_result': result.as_dict(),
                    'required': row.get('required', ()),
                    'forbidden': row.get('forbidden', ()),
                })
        if hold_turns:
            heldout.append({'name': name, 'turns': hold_turns})
    if len(training) != 80 or len(heldout) != 4:
        raise ValueError(
            f'Expected 80 training rows and 4 held scenarios, '
            f'got {len(training)} and {len(heldout)}'
        )
    output_dir.mkdir(parents=True, exist_ok=False)
    train_path = output_dir / 'behavior-train.json'
    heldout_path = output_dir / 'heldout.json'
    train_path.write_text(json.dumps({
        'scope': 'Verified tool result to answer rendering; variants 1-4 only.',
        'examples': training,
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    heldout_path.write_text(json.dumps({
        'scope': 'Renderer validation variant 5; excluded from training.',
        'scenarios': heldout,
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    manifest = {
        'format': 'spora-verified-renderer-data-v1',
        'source_parent': str(parent_path),
        'source_sha256': hashlib.sha256(parent_path.read_bytes()).hexdigest(),
        'train_examples': len(training),
        'held_scenarios': len(heldout),
        'held_turns': sum(len(row['turns']) for row in heldout),
        'train_sha256': hashlib.sha256(train_path.read_bytes()).hexdigest(),
        'heldout_sha256': hashlib.sha256(heldout_path.read_bytes()).hexdigest(),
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
    options = parser.parse_args()
    if options.output.exists():
        raise FileExistsError('Preserve the previous renderer export')
    print(json.dumps(
        export_renderer(options.parent, options.output),
        ensure_ascii=False,
    ), flush=True)
