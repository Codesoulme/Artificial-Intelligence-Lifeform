"""Run the same free-chat prompts on one SPORA backbone."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spora.dialogue_style import assistant_boilerplate


def load_prompts(path):
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if payload.get('format') != 'spora-backbone-free-comparison-v1':
        raise ValueError('Unsupported comparison format')
    scenarios = payload.get('scenarios')
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError('Comparison scenarios are missing')
    return scenarios


def qwen_chat(output, max_new_tokens):
    from scripts.spora_qwen_chat import (
        DEFAULT_BASE,
        DEFAULT_BASE_SHA256,
        DEFAULT_CHECKPOINT,
        load_chat,
        prepare_profile,
    )

    profile = Path(output) / 'profile'
    prepare_profile(DEFAULT_CHECKPOINT, profile)
    return load_chat(SimpleNamespace(
        base_dir=DEFAULT_BASE,
        base_sha256=DEFAULT_BASE_SHA256,
        checkpoint=DEFAULT_CHECKPOINT,
        profile=profile,
        memory_mode='off',
        max_new_tokens=max_new_tokens,
        answer_mode='free',
        json=True,
    ))


def deepseek_chat(
    output,
    adapter=None,
    free_adapter=None,
    device='cuda',
    torch_dtype='float16',
    provenance_memory=None,
):
    from scripts.deepseek_spora_runtime_chat import load_raw_free_chat
    from spora.value_experience import ValueExperienceStore

    store = ValueExperienceStore(
        Path(output) / 'value-experience.jsonl'
    )
    return load_raw_free_chat(
        value_store=store,
        device=device,
        torch_dtype=torch_dtype,
        free_output_adapter_path=adapter,
        free_adapter_path=free_adapter,
        provenance_memory_path=provenance_memory,
    )


def run(args):
    output = Path(args.output)
    if output.exists():
        raise FileExistsError('Preserve the previous comparison output')
    output.mkdir(parents=True)
    scenarios = load_prompts(args.prompts)
    rows = []
    if args.backend == 'qwen':
        chat = qwen_chat(output, args.max_new_tokens)
        chat.allow_auto_continuation = False
    else:
        chat = deepseek_chat(
            output,
            args.deepseek_adapter,
            args.deepseek_free_adapter,
            args.device,
            args.torch_dtype,
            args.provenance_memory,
        )
    queue = output / 'responses.jsonl'
    with queue.open('x', encoding='utf-8') as stream:
        for scenario in scenarios:
            scenario_id = scenario.get('id')
            turns = scenario.get('turns')
            if not isinstance(scenario_id, str) or not isinstance(turns, list):
                raise ValueError('Invalid comparison scenario')
            if args.backend == 'qwen':
                chat.reset()
            else:
                chat.free_history = []
                chat.last_value_experience_id = None
            for index, question in enumerate(turns, 1):
                error = None
                try:
                    if args.backend == 'qwen':
                        result = chat.turn(question)
                    else:
                        result = chat.free_answer(
                            question,
                            max_new_tokens=args.max_new_tokens,
                            think_mode=args.think_mode,
                            repetition_penalty=args.repetition_penalty,
                            no_repeat_ngram_size=args.no_repeat_ngram,
                            do_sample=args.do_sample,
                            temperature=args.temperature,
                            top_p=args.top_p,
                            top_k=args.top_k,
                            num_beams=args.num_beams,
                            include_system=not args.no_system,
                            provenance_mode=args.provenance_mode,
                        )
                except (RuntimeError, ValueError) as failure:
                    result = {}
                    error = str(failure)
                row = {
                    'backend': args.backend,
                    'scenario': scenario_id,
                    'turn': index,
                    'question': question,
                    'answer': result.get('answer'),
                    'source': result.get('source'),
                    'value_reflection_used': bool(
                        result.get('value_reflection_used')
                    ),
                    'provenance_route': result.get(
                        'provenance_route'
                    ),
                    'provenance_facts': result.get(
                        'provenance_facts'
                    ),
                    'do_sample': (
                        args.do_sample
                        if args.backend == 'deepseek'
                        else None
                    ),
                    'temperature': (
                        args.temperature
                        if args.backend == 'deepseek' and args.do_sample
                        else None
                    ),
                    'device': (
                        args.device
                        if args.backend == 'deepseek'
                        else None
                    ),
                    'torch_dtype': (
                        args.torch_dtype
                        if args.backend == 'deepseek'
                        else None
                    ),
                    'error': error,
                }
                row.update(assistant_boilerplate(row['answer'] or ''))
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    summary = {
        'backend': args.backend,
        'scenarios': len(scenarios),
        'turns': len(rows),
        'errors': sum(row['error'] is not None for row in rows),
        'assistant_boilerplate': sum(
            row['assistant_boilerplate']
            for row in rows
        ),
        'responses': str(queue),
        'deepseek_adapter': (
            None
            if args.deepseek_adapter is None
            else str(args.deepseek_adapter)
        ),
        'deepseek_free_adapter': (
            None
            if args.deepseek_free_adapter is None
            else str(args.deepseek_free_adapter)
        ),
    }
    (output / 'result.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backend', choices=('qwen', 'deepseek'))
    parser.add_argument('output', type=Path)
    parser.add_argument(
        '--prompts',
        type=Path,
        default=ROOT / 'data/backbone-free-comparison-20261213.json',
    )
    parser.add_argument('--max-new-tokens', type=int, default=192)
    parser.add_argument(
        '--think-mode',
        choices=('raw', 'closed'),
        default='closed',
    )
    parser.add_argument('--repetition-penalty', type=float, default=1.0)
    parser.add_argument('--no-repeat-ngram', type=int, default=0)
    parser.add_argument('--do-sample', action='store_true')
    parser.add_argument('--temperature', type=float, default=0.6)
    parser.add_argument('--top-p', type=float, default=0.95)
    parser.add_argument('--top-k', type=int, default=0)
    parser.add_argument('--num-beams', type=int, default=1)
    parser.add_argument('--no-system', action='store_true')
    parser.add_argument(
        '--provenance-mode',
        default='off',
    )
    parser.add_argument('--seed', type=int, default=71393)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument(
        '--torch-dtype',
        choices=('float16', 'float32'),
        default='float16',
    )
    parser.add_argument('--deepseek-adapter', type=Path)
    parser.add_argument('--deepseek-free-adapter', type=Path)
    parser.add_argument('--provenance-memory', type=Path)
    options = parser.parse_args()
    if (
        not 0 < options.temperature <= 2
        or not 0 < options.top_p <= 1
        or options.top_k < 0
        or options.num_beams < 1
    ):
        parser.error('Sampling settings are invalid')
    torch.manual_seed(options.seed)
    run(options)
