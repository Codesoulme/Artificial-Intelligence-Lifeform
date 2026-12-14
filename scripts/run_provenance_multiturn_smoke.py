"""Run provenance/ordinary turns in one local process and record routes."""

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.deepseek_spora_runtime_chat import (
    DEFAULT_PROVENANCE_MEMORY,
    load_raw_free_chat,
)
from spora.value_experience import ValueExperienceStore


def run(args):
    questions = [
        line.strip()
        for line in Path(args.questions).read_text(
            encoding='utf-8'
        ).splitlines()
        if line.strip()
    ]
    if not questions:
        raise ValueError('No smoke questions')
    store = ValueExperienceStore(args.journal)
    chat = load_raw_free_chat(
        value_store=store,
        provenance_memory_path=args.provenance_memory,
    )
    rows = []
    for question in questions:
        result = chat.free_answer(
            question,
            max_new_tokens=args.max_new_tokens,
            provenance_mode='auto',
        )
        rows.append({
            'question': question,
            'answer': result['answer'],
            'provenance_mode': result['provenance_mode'],
            'provenance_route': result['provenance_route'],
            'provenance_facts': result['provenance_facts'],
            'value_experience_id': result['value_experience_id'],
        })
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({
            'format': 'spora-provenance-multiturn-smoke-v1',
            'questions': str(args.questions),
            'provenance_memory': str(args.provenance_memory),
            'journal': str(args.journal),
            'rows': rows,
        }, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'rows': len(rows),
        'memory_copy': sum(
            row['provenance_route'] == 'memory_copy'
            for row in rows
        ),
        'memory_seed': sum(
            row['provenance_route'] == 'memory_seed'
            for row in rows
        ),
        'off': sum(
            row['provenance_route'] == 'off'
            for row in rows
        ),
        'formation': sum(
            row['provenance_route'] == 'formation'
            for row in rows
        ),
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--questions',
        type=Path,
        default=ROOT / 'data/spora-provenance-multiturn-smoke-v1-20261213.txt',
    )
    parser.add_argument(
        '--provenance-memory',
        type=Path,
        default=DEFAULT_PROVENANCE_MEMORY,
    )
    parser.add_argument(
        '--journal',
        type=Path,
        default=ROOT / 'runs/research/deepseek-provenance-multiturn-journal-v2.jsonl',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=ROOT / 'runs/research/deepseek-provenance-multiturn-responses-v2.json',
    )
    parser.add_argument('--max-new-tokens', type=int, default=80)
    options = parser.parse_args()
    if options.max_new_tokens < 1:
        parser.error('Token budget must be positive')
    run(options)
