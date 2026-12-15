"""Compare free and grammar-guided presentation on matched synthetic requests."""

import argparse
import json
from pathlib import Path

from scripts.audit_spora_generative_ui_constrained import FORMAT, generate, parse_generative_ui
from spora.generative_ui_terminal import render_terminal_ui


def record(**fields):
    return dict(type='object', properties=fields, required=list(fields), additionalProperties=False)


SCHEMA = record(
    mode=dict(type='string', enum=['text', 'ui', 'mixed']),
    text=dict(type='string', maxLength=100),
    layout=dict(type='string', enum=['none', 'row', 'col']),
    buttons=dict(type='array', maxItems=4, items=record(
        label=dict(type='string', minLength=1, maxLength=20),
        intent=dict(type='string', minLength=1, maxLength=20))),
)
CONTRACT = ('只输出一个 JSON 对象。mode 按请求选择 text、ui 或 mixed。text 为简短正文，无正文时为空字符串。'
            'layout 取 none（无按钮）、row（横排）或 col（竖排）。buttons 为按钮数组，无按钮时为空数组。'
            '每个按钮的 label 是显示名称，intent 是该选项的原名。只在需要交互时提供按钮。'
            '例如 {"text":"","layout":"row","buttons":[{"label":"示例","intent":"示例"}]}。\n')


def cases():
    for name, first, second, layout, direction in (
        ('sound', ('静音', '静音'), ('响铃', '响铃'), 'col', '从上到下'),
        ('light', ('夜间', '夜间'), ('日间', '日间'), 'row', '从左到右'),
    ):
        context = f'{first[0]}表示{first[1]}，{second[0]}表示{second[1]}。'
        explain = f'用一句话说清{first[0]}和{second[0]}分别是什么意思。'
        choose = f'按上述顺序{direction}给我两个可点击的选项，让我自己决定。'
        for kind, request in [('text', explain + '不要按钮，只要文字。'),
                              ('ui', choose + '不要解释。'), ('mixed', explain + choose)]:
            yield dict(scene=name, kind=kind, request=context + request,
                       facts=[first, second], layout=layout)


def unique_keys(items):
    if len(dict(items)) != len(items):
        raise ValueError('Duplicate key')
    return dict(items)


def decode(raw):
    data = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(data, dict) or set(data) != set(SCHEMA['properties']):
        raise ValueError('Unexpected fields')
    mode, text, layout, buttons = data['mode'], data['text'], data['layout'], data['buttons']
    if (mode not in ('text', 'ui', 'mixed') or not isinstance(text, str) or len(text) > 100 or not isinstance(buttons, list)
            or len(buttons) > 4 or layout not in ('none', 'row', 'col')):
        raise ValueError('Invalid presentation')
    if mode == 'text' and layout == 'none' and not buttons and text.strip():
        return mode, text.strip(), None
    if mode == 'ui' and layout == 'none' and not buttons and not text.strip():
        raise ValueError('UI mode needs controls')
    if mode not in ('ui', 'mixed') or layout == 'none' or not buttons:
        raise ValueError('Layout and buttons disagree or empty answer')
    children = []
    for i, button in enumerate(buttons):
        if (not isinstance(button, dict) or set(button) != {'label', 'intent'} or
                not all(isinstance(v, str) and v.strip() and len(v) <= 20 for v in button.values())):
            raise ValueError('Invalid button')
        label = button['label']
        children.append(dict(id=f'b{i}', type='button', props=dict(label=label), actions=[dict(
            id=f'a{i}', kind='select', label=label, payload=dict(intent=button['intent']))]))
    spec = parse_generative_ui(dict(format=FORMAT, root=dict(id='root', type=layout, children=children)))
    if mode == 'ui' and text.strip():
        raise ValueError('UI mode must not contain prose')
    if mode == 'mixed' and not text.strip():
        raise ValueError('Mixed mode needs prose')
    return mode, text.strip(), spec


def assess(case, raw, ended):
    if not ended:
        return dict(valid=False, passed=False, error='truncated')
    try:
        mode, text, spec = decode(raw)
    except (ValueError, RecursionError) as error:
        return dict(valid=False, passed=False, error=str(error))
    pairs = [(n.props['label'], n.actions[0].payload['intent']) for n in spec.root.children] if spec else []
    needs_ui = case['kind'] != 'text'
    expected = [(label, label) for label, _ in case['facts']] if needs_ui else []
    checks = dict(mode=mode == case['kind'], controls=pairs == expected,
                  layout=bool(spec and spec.root.type == case['layout']) if needs_ui else spec is None,
                  mentions=all(label in text for label, _ in case['facts'])
                  if case['kind'] != 'ui' else not text)
    return dict(valid=True, mode=mode, checks=checks, passed=all(checks.values()),
                rendered=render_terminal_ui(spec) if spec else None)


def schema_parser(alphabet):
    from lmformatenforcer import CharacterLevelParserConfig, JsonSchemaParser

    # LMFE 0.11.3 caches the alphabet for minLength before the token enforcer sets it.
    return JsonSchemaParser(SCHEMA, config=CharacterLevelParserConfig(alphabet=alphabet))


def run(output, limit):
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha, torch, AutoTokenizer, AutoModelForCausalLM
    from lmformatenforcer.integrations.transformers import (
        build_token_enforcer_tokenizer_data, build_transformers_prefix_allowed_tokens_fn,
    )

    if output.exists():
        raise FileExistsError(output)
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Backbone digest mismatch')
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, torch_dtype=torch.float16, attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)
    token_data = build_token_enforcer_tokenizer_data(tokenizer)
    rows = []
    for case in cases():
        for condition in ('free', 'grammar'):
            allowed = None
            if condition == 'grammar':
                allowed = build_transformers_prefix_allowed_tokens_fn(
                    token_data, schema_parser(token_data.tokenizer_alphabet))
            raw, count, seconds, ended = generate(model, tokenizer, CONTRACT + case['request'],
                                                  allowed=allowed, limit=limit)
            score = assess(case, raw, ended)
            rows.append(dict(**case, condition=condition, raw=raw, tokens=count, seconds=seconds,
                             ended=ended, score=score))
            print(case['scene'], case['kind'], condition, score['valid'], score['passed'], flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(dict(format='spora-open-ui-v2', script_sha256=sha(Path(__file__)),
                       model_sha256=WEIGHT_SHA, contract=CONTRACT, schema=SCHEMA, rows=rows,
                       max_new_tokens=limit, closed_think=True, synthetic=True, training=False,
                       limitations=['Button-only dialect. Fixed select action kind and generated node IDs.',
                                    'Mention coverage is not factual review or proof of execution.']),
                  stream, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--max-new-tokens', type=int, default=256)
    args = parser.parse_args()
    run(args.output, args.max_new_tokens)
