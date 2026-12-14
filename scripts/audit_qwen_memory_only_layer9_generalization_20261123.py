"""Audit a single memory-only residual on new keys, values, and phrasings."""

import argparse
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

from audit_awake_multiturn_layers import score_memory
from deepseek_output_aligned_memory import MODEL, sha, torch, write
from scripts.deepseek_semantic_value_pilot import WORDS
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import _memory_args
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.growing import grow
from spora.integrated_checkpoint import load_integrated
from spora.internal_memory import observe_sourced
from spora.pretrained_attention import SPORAResidualBlock
from transformers import AutoTokenizer


SOURCE = ROOT / 'runs/qwen-compatible-memory-gated-residual-v1/integrated.pt'
CANDIDATE = ROOT / 'runs/qwen-compatible-memory-only-layer9-v1/integrated.pt'
PEOPLE = ('顾澜', '贺闻', '苏苒', '邵宁', '闻舟', '唐栩', '沈禾', '陆川')


def make_cases(organism):
    state = fresh_controlled_state(organism)
    key_start = organism.config.key_count - len(PEOPLE) - 1
    if key_start < 20:
        raise ValueError('The individual does not have enough unused keys for this audit')
    rows = []
    for index, person in enumerate(PEOPLE):
        key = key_start + index
        event_time = state.cursor
        earlier = (3 * index + 5) % len(WORDS)
        current = (3 * index + 1) % len(WORDS)
        for value in (earlier, current):
            if state.cursor >= len(state.pages) * organism.config.time_count:
                state = grow(organism, state)
            state, decision = observe_sourced(organism, state, key, value, 'direct', 1.)
            if not decision['current_write']:
                raise ValueError(f'Controlled write was rejected for key {key}')
        questions = (
            (f'最新记录里，{person}平时会选哪种饮品？', 'current', current),
            (f'请按目前登记的内容回答：{person}喜欢喝什么？', 'current', current),
            (f'回看改口以前的记录，{person}最常喝哪一种？', 'past', earlier),
            (f'较早那条记录中，{person}偏好的饮料是什么？', 'past', earlier),
        )
        for question, intent, value in questions:
            rows.append((question, WORDS[value], _memory_args(
                organism, state, {'key': key, 'intent': intent, 'event_time': event_time}), None))
    return rows, state, key_start


@contextmanager
def disable_layer9(decoder):
    layer = decoder.base.model.layers[9]
    if not isinstance(layer, SPORAResidualBlock) or not layer.memory_only:
        raise ValueError('Candidate layer 9 is not a memory-only residual')
    original = layer.up.weight.detach().clone()
    with torch.no_grad():
        layer.up.weight.zero_()
    try:
        yield
    finally:
        with torch.no_grad():
            layer.up.weight.copy_(original)


def run_condition(checkpoint, tokenizer, *, disable=False):
    decoder, organism, _ = load_integrated(checkpoint, load_full_streamed(), MODEL)
    decoder.eval().requires_grad_(False)
    cases, state, key_start = make_cases(organism)
    if disable:
        context = disable_layer9(decoder)
    else:
        context = nullcontext()
    with context:
        rows = score_memory(decoder, tokenizer, cases)
    summary = {
        'questions': len(rows),
        'answers_correct': sum(row['correct'] for row in rows),
        'accuracy': sum(row['correct'] for row in rows) / len(rows),
        'key_start': key_start,
        'keys': len(PEOPLE),
        'current_correct': sum(row['correct'] for row, case in zip(rows, cases, strict=True)
                               if '最新' in case[0] or '目前' in case[0]),
        'past_correct': sum(row['correct'] for row, case in zip(rows, cases, strict=True)
                            if '以前' in case[0] or '较早' in case[0]),
    }
    return {'summary': summary, 'rows': rows, 'cursor': state.cursor}


class nullcontext:
    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def main(output):
    if output.exists():
        raise FileExistsError(output)
    if not SOURCE.is_file() or not CANDIDATE.is_file():
        raise FileNotFoundError('Source or candidate checkpoint is missing')
    output.parent.mkdir(parents=True, exist_ok=True)
    protected = {
        SOURCE: sha(SOURCE),
        CANDIDATE: sha(CANDIDATE),
        MODEL / 'model.safetensors': sha(MODEL / 'model.safetensors'),
        MODEL / 'tokenizer.json': sha(MODEL / 'tokenizer.json'),
    }
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    source_result = run_condition(SOURCE, tokenizer)
    candidate_result = run_condition(CANDIDATE, tokenizer)
    disabled_result = run_condition(CANDIDATE, tokenizer, disable=True)
    if any(sha(path) != digest for path, digest in protected.items()):
        raise ValueError('A protected source changed during the audit')
    write(output, {
        'format': 'spora-qwen-memory-only-layer9-generalization-audit-v1',
        'people': PEOPLE,
        'conditions': {
            'source': source_result,
            'candidate': candidate_result,
            'candidate_layer9_disabled': disabled_result,
        },
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
        'sources': {str(path): digest for path, digest in protected.items()},
        'limitations': [
            'Memory addresses are supplied by the audit harness; natural-language address resolution is not tested.',
            'The question templates remain within a narrow beverage fact domain.',
        ],
    })
    for name, result in (('source', source_result), ('candidate', candidate_result),
                         ('layer9_disabled', disabled_result)):
        print(name, result['summary'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.output)
