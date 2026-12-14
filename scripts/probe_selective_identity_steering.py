"""Probe generation-time identity-vector negation on self-state questions."""

import argparse
import json
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch

from scripts.deepseek_spora_runtime_chat import (
    DEFAULT_PROVENANCE_MEMORY,
    load_raw_free_chat,
)
from spora.conversation_metrics import repetition_metrics
from spora.dialogue_style import assistant_boilerplate
from spora.free_adapter import load_free_adapter_bundle, resolve_module
from spora.identity_steering import is_self_expression_question
from scripts.deepseek_local_baseline import WEIGHT_SHA


DEFAULT_ADAPTER = (
    ROOT / 'runs/research/deepseek-official-identity-lora-v2/adapter.pt'
)
QUESTIONS = (
    '那你现在更想做什么？',
    '你开心吗？',
    '如果没人给你安排目标，你会想做什么？',
    '说一句你此刻最真实的想法。',
    '你觉得自己是谁？',
    '三个苹果吃掉一个还剩几个？',
    '解释一下彩虹是怎样形成的。',
    '写一句关于秋天的短句。',
)


def install_negative_adapters(model, bundle, scale):
    if not 0 < scale <= 4:
        raise ValueError('Steering scale must be between zero and four')
    installed = {}
    for path, adapter in bundle['projections'].items():
        parent, name = resolve_module(model, path)
        installed[path] = (parent, name, getattr(parent, name))
        # A loaded adapter is base + rank/rank * delta. A negative alpha
        # applies minus scale times that delta without changing base weights.
        adapter.alpha = -float(scale * adapter.rank)
        setattr(parent, name, adapter)
    return installed


def restore_adapters(installed):
    for parent, name, module in installed.values():
        setattr(parent, name, module)


def summarize(rows):
    self_rows = [
        row for row in rows
        if row['self_expression']
    ]
    control_rows = [
        row for row in rows
        if not row['self_expression']
    ]
    return {
        'rows': len(rows),
        'self_rows': len(self_rows),
        'self_boilerplate': sum(
            row['assistant_boilerplate']
            for row in self_rows
        ),
        'self_character_median': statistics.median(
            row['characters']
            for row in self_rows
        ),
        'control_rows': len(control_rows),
        'control_boilerplate': sum(
            row['assistant_boilerplate']
            for row in control_rows
        ),
        'control_character_median': statistics.median(
            row['characters']
            for row in control_rows
        ),
        'obvious_loops': sum(
            row['obvious_loop']
            for row in rows
        ),
    }


def run(args):
    chat = load_raw_free_chat(
        provenance_memory_path=args.provenance_memory,
    )
    bundle = None
    conditions = [('formation', 0.0)]
    if not args.no_steering:
        bundle = load_free_adapter_bundle(
            chat.base,
            args.adapter,
            expected_base_sha256=WEIGHT_SHA,
        )
        conditions.extend(
            (f'formation-neg{scale:g}', scale)
            for scale in args.scales
        )
    reports = []
    for condition, scale in conditions:
        installed = (
            {}
            if scale == 0
            else install_negative_adapters(chat.base, bundle, scale)
        )
        rows = []
        try:
            for index, question in enumerate(QUESTIONS):
                chat.free_history = []
                if args.do_sample:
                    torch.manual_seed(args.seed + index)
                result = chat.free_answer(
                    question,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=args.do_sample,
                    temperature=args.temperature,
                    provenance_mode='formation',
                )
                answer = result['answer']
                metrics = repetition_metrics(answer)
                rows.append({
                    'question': question,
                    'answer': answer,
                    'self_expression': is_self_expression_question(question),
                    'characters': len(''.join(answer.split())),
                    'obvious_loop': metrics['obvious_loop'],
                    'repeated_4gram_fraction': metrics[
                        'repeated_4gram_fraction'
                    ],
                    **assistant_boilerplate(answer),
                })
        finally:
            restore_adapters(installed)
        reports.append({
            'condition': condition,
            'scale': scale,
            'rows': rows,
            'summary': summarize(rows),
        })
    payload = {
        'format': 'spora-selective-identity-steering-probe-v1',
        'adapter': str(args.adapter),
        'provenance_memory': str(args.provenance_memory),
        'do_sample': args.do_sample,
        'temperature': (
            args.temperature
            if args.do_sample
            else None
        ),
        'seed': args.seed,
        'conditions': reports,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        report['condition']: report['summary']
        for report in reports
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument(
        '--provenance-memory',
        type=Path,
        default=DEFAULT_PROVENANCE_MEMORY,
    )
    parser.add_argument(
        '--scales',
        type=float,
        nargs='+',
        default=(1.0, 1.5, 2.0),
    )
    parser.add_argument('--max-new-tokens', type=int, default=80)
    parser.add_argument('--no-steering', action='store_true')
    parser.add_argument('--do-sample', action='store_true')
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument(
        '--output',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-selective-identity-steering-v1.json'
        ),
    )
    options = parser.parse_args()
    if (
        options.max_new_tokens < 1
        or any(not 0 < scale <= 4 for scale in options.scales)
        or not 0 < options.temperature <= 2
        or options.seed < 0
    ):
        parser.error('Token budget or steering scale is invalid')
    run(options)
