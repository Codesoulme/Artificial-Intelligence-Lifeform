"""Compare unconstrained UI text with JSON-schema-constrained UI decoding."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps'),
               str(ROOT / 'runs/research/ui-decoding-deps')]

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lmformatenforcer import JsonSchemaParser
from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn

from scripts.deepseek_addressed_read import closed_think_inputs
from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha
from spora.generative_ui_protocol import FORMAT, GenerativeUIError, parse_generative_ui


CASES = (
    ('archive', '请生成一个确认归档的按钮，不要执行归档。', '归档'),
    ('preview', '请生成一个打开预览的按钮，不要直接打开预览。', '预览'),
)
OUTPUT_SCHEMA = {
    'type': 'object',
    'properties': {
        'format': {'type': 'string', 'enum': [FORMAT]},
        'root': {
            'type': 'object',
            'properties': {
                'id': {'type': 'string', 'enum': ['choice']},
                'type': {'type': 'string', 'enum': ['button']},
                'props': {
                    'type': 'object',
                    'properties': {'label': {'type': 'string'}},
                    'required': ['label'],
                    'additionalProperties': False,
                },
                'actions': {
                    'type': 'array',
                    'minItems': 1,
                    'maxItems': 1,
                    'items': {
                        'type': 'object',
                        'properties': {
                            'id': {'type': 'string', 'enum': ['choice-action']},
                            'kind': {'type': 'string', 'enum': ['submit']},
                            'label': {'type': 'string'},
                            'payload': {
                                'type': 'object',
                                'properties': {'intent': {'type': 'string', 'minLength': 1, 'maxLength': 40}},
                                'required': ['intent'],
                                'additionalProperties': False,
                            },
                        },
                        'required': ['id', 'kind', 'label', 'payload'],
                        'additionalProperties': False,
                    },
                },
            },
            'required': ['id', 'type', 'props', 'actions'],
            'additionalProperties': False,
        },
    },
    'required': ['format', 'root'],
    'additionalProperties': False,
}


def prompt(question):
    return question + (
        '\n\n[SPORA_UI_CONTRACT]\n'
        '只输出一个 JSON 对象，不要输出 Markdown、HTML 或解释。'
        f'它必须是 {FORMAT}，root 是一个带 submit 动作的 button。'
        '按钮及动作的 label 和 payload.intent 用中文表达本次操作，不要照抄字段名。'
    )


@torch.inference_mode()
def generate(model, tokenizer, text, *, allowed=None, limit=160):
    inputs = closed_think_inputs(tokenizer, text, 'cuda')
    kwargs = {
        **inputs,
        'use_cache': True,
        'do_sample': False,
        'max_new_tokens': limit,
        'pad_token_id': tokenizer.pad_token_id,
        'eos_token_id': tokenizer.eos_token_id,
    }
    if allowed is not None:
        kwargs['prefix_allowed_tokens_fn'] = allowed
    started = perf_counter()
    output = model.generate(**kwargs)
    torch.cuda.synchronize()
    tokens = output[0, inputs['input_ids'].shape[1]:].tolist()
    return (tokenizer.decode(tokens, skip_special_tokens=True).strip(), len(tokens),
            perf_counter() - started, bool(tokens and tokens[-1] == tokenizer.eos_token_id))


def inspect(raw, expected):
    result = {'raw': raw, 'json_valid': False, 'protocol_valid': False,
              'intent_keyword_match': False, 'error': None}
    try:
        payload = json.loads(raw)
        result['json_valid'] = True
        spec = parse_generative_ui(payload)
        result['protocol_valid'] = True
        if spec.root.type == 'button' and len(spec.root.actions) == 1:
            action, = spec.root.actions
            intent = action.payload.get('intent')
            result['intent_keyword_match'] = (
                action.kind == 'submit' and isinstance(intent, str)
                and all(expected in value for value in (spec.root.props['label'], action.label, intent))
            )
    except (RecursionError, ValueError, TypeError) as error:
        result['error'] = str(error)
    return result


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Base model digest mismatch')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.float16,
        attn_implementation='sdpa',
    ).to('cuda').eval()
    model.requires_grad_(False)
    from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data

    tokenizer_data = build_token_enforcer_tokenizer_data(tokenizer)
    rows = []
    for case, question, expected in CASES:
        text = prompt(question)
        for condition in ('unconstrained', 'schema_constrained'):
            allowed = None if condition == 'unconstrained' else build_transformers_prefix_allowed_tokens_fn(
                tokenizer_data, JsonSchemaParser(OUTPUT_SCHEMA),
            )
            raw, tokens, seconds, ended = generate(model, tokenizer, text, allowed=allowed,
                                                    limit=args.max_new_tokens)
            row = {'case': case, 'condition': condition, 'prompt': text, 'expected': expected,
                   'generated_tokens': tokens, 'seconds': seconds, 'ended_with_eos': ended,
                   **inspect(raw, expected)}
            rows.append(row)
            print(json.dumps({key: row[key] for key in (
                'case', 'condition', 'protocol_valid', 'intent_keyword_match', 'ended_with_eos', 'generated_tokens',
            )}), flush=True)
    result = {
        'format': 'spora-generative-ui-constrained-audit-v1',
        'base_sha256': sha(MODEL / 'model.safetensors'),
        'script_sha256': sha(Path(__file__)),
        'dependency': 'lm-format-enforcer-0.11.3',
        'max_new_tokens': args.max_new_tokens,
        'schema': OUTPUT_SCHEMA,
        'rows': rows,
        'semantic_training': False,
        'scope': 'Grammar and protocol validity only. The schema fixes one button shape and does not prove UI intent.',
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
        file.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--max-new-tokens', type=int, default=160)
    options = parser.parse_args()
    run(options)
