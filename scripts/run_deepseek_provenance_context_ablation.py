"""Compare neutral provenance facts in system or user context."""

import argparse
import json
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from scripts.deepseek_spora_runtime_chat import load_raw_free_chat
from spora.conversation_metrics import repetition_metrics
from spora.dialogue_style import assistant_boilerplate
from spora.provenance import VALID_MODES
from spora.provenance_usage import provenance_usage


DEV = ROOT / 'data/spora-provenance-curriculum-dev-v2-20261213.json'


def load_questions(path):
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    examples = payload.get('examples')
    if not isinstance(examples, list) or not examples:
        raise ValueError('Development examples are missing')
    return [
        {
            'id': f'{Path(path).stem}-{index}',
            'category': example['category'],
            'question': example['messages'][0]['content'],
            'expected': example['messages'][1]['content'],
        }
        for index, example in enumerate(examples)
    ]


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    questions = load_questions(args.dev_data)
    if args.limit is not None:
        questions = questions[:args.limit]
    chat = load_raw_free_chat(
        device=args.device,
        torch_dtype=args.torch_dtype,
        free_adapter_path=args.adapter,
    )
    rows = []
    for mode in args.modes:
        for question in questions:
            chat.free_history = []
            chat.last_value_experience_id = None
            result = chat.free_answer(
                question['question'],
                max_new_tokens=args.max_new_tokens,
                think_mode='closed',
                provenance_mode=mode,
                repetition_penalty=args.repetition_penalty,
                no_repeat_ngram_size=args.no_repeat_ngram,
                evidence_copy_target_mass=args.evidence_copy_target_mass,
                evidence_copy_strength=args.evidence_copy_strength,
            )
            answer = result['answer']
            usage = provenance_usage(
                answer,
                result['provenance_evidence'],
            )
            rows.append({
                **question,
                'mode': mode,
                'answer': answer,
                'provenance_facts': result['provenance_facts'],
                'provenance_evidence': result['provenance_evidence'],
                'evidence_copy': result['evidence_copy'],
                **usage,
                **assistant_boilerplate(answer),
                **repetition_metrics(answer),
            })
    summaries = {}
    for mode in args.modes:
        selected = [row for row in rows if row['mode'] == mode]
        lengths = [len(''.join(row['answer'].split())) for row in selected]
        summaries[mode] = {
            'questions': len(selected),
            'assistant_boilerplate': sum(
                row['assistant_boilerplate']
                for row in selected
            ),
            'obvious_loops': sum(
                row['obvious_loop']
                for row in selected
            ),
            'mean_4gram_repeat_fraction': (
                sum(
                    row['repeated_4gram_fraction']
                    for row in selected
                )
                / len(selected)
            ),
            'character_median': statistics.median(lengths),
            'facts_retrieved': sum(
                bool(row['provenance_facts'])
                for row in selected
            ),
            'evidence_used_threshold': sum(
                row['evidence_used_threshold']
                for row in selected
            ),
            'exact_evidence_contained': sum(
                row['exact_evidence_contained']
                for row in selected
            ),
            'mean_max_coverage': (
                sum(
                    row['max_evidence_coverage']
                    for row in selected
                )
                / len(selected)
            ),
            'mean_copy_gate': (
                sum(
                    row['evidence_copy']['mean_gate']
                    for row in selected
                    if row['evidence_copy'] is not None
                )
                / max(
                    1,
                    sum(
                        row['evidence_copy'] is not None
                        for row in selected
                    ),
                )
            ),
        }
    result = {
        'format': 'spora-provenance-context-ablation-v1',
        'device': args.device,
        'torch_dtype': args.torch_dtype,
        'modes': list(args.modes),
        'adapter': (
            None if args.adapter is None else str(args.adapter)
        ),
        'evidence_copy_target_mass': args.evidence_copy_target_mass,
        'evidence_copy_strength': args.evidence_copy_strength,
        'repetition_penalty': args.repetition_penalty,
        'no_repeat_ngram': args.no_repeat_ngram,
        'summaries': summaries,
        'rows': rows,
        'limitations': [
            'Assistant boilerplate is an observable surface indicator.',
            'No automatic metric proves provenance understanding or semantic quality.',
        ],
    }
    (output / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(summaries, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dev-data', type=Path, default=DEV)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument(
        '--torch-dtype',
        choices=('float16', 'float32'),
        default='float16',
    )
    parser.add_argument('--max-new-tokens', type=int, default=80)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--repetition-penalty', type=float, default=1.0)
    parser.add_argument('--no-repeat-ngram', type=int, default=0)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument(
        '--evidence-copy-target-mass',
        type=float,
        default=0.35,
    )
    parser.add_argument(
        '--evidence-copy-strength',
        type=float,
        default=8.0,
    )
    parser.add_argument(
        '--modes',
        nargs='+',
        choices=tuple(VALID_MODES),
        default=[
            'off',
            'system',
            'user',
            'memory',
            'memory_focus',
            'memory_soft',
            'memory_copy',
        ],
    )
    parser.add_argument('--seed', type=int, default=71394)
    options = parser.parse_args()
    if options.max_new_tokens < 1:
        parser.error('max-new-tokens must be positive')
    if (
        options.limit is not None
        and options.limit < 1
        or not 1 <= options.repetition_penalty <= 2
        or not 0 <= options.no_repeat_ngram <= 8
    ):
        parser.error('Decode limits are invalid')
    if (
        not 0 < options.evidence_copy_target_mass <= 1
        or options.evidence_copy_strength <= 0
    ):
        parser.error('Evidence copy settings must be positive')
    torch.manual_seed(options.seed)
    run(options)
