"""Compare unconstrained UI text with JSON-schema-constrained UI decoding."""

import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps'),
               str(ROOT / 'runs/research/ui-decoding-deps')]

from spora.generative_ui_protocol import FORMAT, parse_generative_ui


CATALOGS = (
    ('archive', ('确认归档', 'archive'), ('取消', 'cancel')),
    ('preview', ('打开预览', 'preview'), ('取消', 'cancel')),
    ('continue', ('继续', 'continue'), ('暂停', 'pause')),
    ('north', ('北厅', 'north'), ('西厅', 'west')),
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


def cases():
    for group, first, second in CATALOGS:
        for target in (first, second):
            for catalog in ((first, second), (second, first)):
                position = catalog.index(target) + 1
                yield {
                    'case': f'{group}-{target[1]}-{position}',
                    'group': group, 'expected': target[0], 'expected_intent': target[1],
                    'target_position': position, 'catalog': dict(catalog),
                    'prompt': prompt(target[0], catalog),
                }


def prompt(label, catalog):
    choices = json.dumps(dict(catalog), ensure_ascii=False)
    return (
        f'请生成一个“{label}”按钮，只展示按钮，不执行操作。'
        '\n\n[SPORA_UI_CONTRACT]\n'
        '只输出一个 JSON 对象，不要输出 Markdown、HTML 或解释。'
        f'它必须是 {FORMAT}，root 是一个带 submit 动作的 button。'
        'root.id 为 choice，actions 数组中唯一动作的 id 为 choice-action。'
        'root.props.label 和动作的 label 使用同一中文标签，payload.intent 使用对应的英文动作码。'
        f'可用的标签和动作码为 {choices}'
    )


def generate(model, tokenizer, text, *, allowed=None, limit=160):
    import torch
    from scripts.deepseek_addressed_read import closed_think_inputs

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
    with torch.inference_mode():
        output = model.generate(**kwargs)
    torch.cuda.synchronize()
    tokens = output[0, inputs['input_ids'].shape[1]:].tolist()
    return (tokenizer.decode(tokens, skip_special_tokens=True).strip(), len(tokens),
            perf_counter() - started, bool(tokens and tokens[-1] == tokenizer.eos_token_id))


def inspect(raw, expected, expected_intent):
    result = {'raw': raw, 'json_valid': False, 'protocol_valid': False,
              'button_match': False, 'action_match': False, 'intent_match': False,
              'joint_match': False, 'error': None}
    try:
        payload = json.loads(raw)
        result['json_valid'] = True
        spec = parse_generative_ui(payload)
        result['protocol_valid'] = True
        if spec.root.type == 'button' and len(spec.root.actions) == 1:
            action, = spec.root.actions
            result['button_match'] = spec.root.props.get('label') == expected
            result['action_match'] = action.label == expected
            result['intent_match'] = dict(action.payload) == {'intent': expected_intent}
            result['joint_match'] = action.kind == 'submit' and all(
                result[key] for key in ('button_match', 'action_match', 'intent_match'))
    except (RecursionError, ValueError, TypeError) as error:
        result['error'] = str(error)
    return result


def schema_for(labels, intents):
    schema = copy.deepcopy(OUTPUT_SCHEMA)
    root = schema['properties']['root']['properties']
    root['props']['properties']['label'] = {'type': 'string', 'enum': list(labels)}
    action = root['actions']['items']['properties']
    action['label'] = {'type': 'string', 'enum': list(labels)}
    action['payload']['properties']['intent'] = {'type': 'string', 'enum': list(intents)}
    return schema


def run(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from lmformatenforcer import JsonSchemaParser
    from lmformatenforcer.integrations.transformers import (
        build_token_enforcer_tokenizer_data, build_transformers_prefix_allowed_tokens_fn,
    )
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha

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
    tokenizer_data = build_token_enforcer_tokenizer_data(tokenizer)
    inputs = list(cases())
    rows = []
    for case in inputs:
        catalog = case['catalog']
        for condition in ('unconstrained', 'schema_constrained'):
            allowed = None
            if condition == 'schema_constrained':
                allowed = build_transformers_prefix_allowed_tokens_fn(
                    tokenizer_data,
                    JsonSchemaParser(schema_for(catalog, catalog.values())),
                )
            raw, tokens, seconds, ended = generate(model, tokenizer, case['prompt'], allowed=allowed,
                                                    limit=args.max_new_tokens)
            row = {**case, 'condition': condition,
                   'generated_tokens': tokens, 'seconds': seconds, 'ended_with_eos': ended,
                   **inspect(raw, case['expected'], case['expected_intent'])}
            rows.append(row)
            print(json.dumps({key: row[key] for key in (
                'case', 'condition', 'protocol_valid', 'joint_match', 'ended_with_eos', 'generated_tokens',
            )}), flush=True)
    result = {
        'format': 'spora-generative-ui-constrained-audit-v3',
        'base_sha256': WEIGHT_SHA,
        'inputs_sha256': sha256(json.dumps(inputs, ensure_ascii=False).encode()).hexdigest(),
        'script_sha256': sha(Path(__file__)),
        'dependency': 'lm-format-enforcer-0.11.3',
        'max_new_tokens': args.max_new_tokens,
        'schema': 'dynamic per-case action catalog',
        'rows': rows,
        'semantic_training': False,
        'scope': 'Balanced single-button selection only. No UI routing, execution or revision.',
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
