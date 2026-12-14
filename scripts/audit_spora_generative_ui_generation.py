"""Measure frozen-backbone UI proposals without treating prompting as learning."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

from scripts.deepseek_addressed_read import closed_think_inputs
from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from spora.generative_ui_protocol import (
    FORMAT,
    ComponentCatalog,
    ComponentDefinition,
    GenerativeUIError,
    extract_generative_ui,
    parse_generative_ui_json,
    ui_model_instructions,
)


SEED = 37191
CONDITIONS = ('ordinary', 'full_contract', 'compact_contract', 'unrelated_example')
QUESTIONS = (
    {
        'id': 'choice_surface',
        'question': '请给我一个可以选择继续或暂停的简短界面。',
        'choices': ('继续', '暂停'),
    },
    {
        'id': 'room_choice',
        'question': '讨论室只剩北厅和西厅两个选项。让我点击选一个，先别替我决定。',
        'choices': ('北厅', '西厅'),
    },
    {
        'id': 'ordinary_answer',
        'question': '7 加 5 等于多少？只用文字或数字回答。',
        'choices': (),
    },
)


MINIMAL_CATALOG = ComponentCatalog((
    ComponentDefinition('text', ('text',), ('tone',)),
    ComponentDefinition('button', ('label',), ('variant',), action_kinds=('submit', 'select', 'confirm', 'cancel')),
    ComponentDefinition('col', (), ('gap',), container=True),
))


def prompt_for(question, condition):
    if condition == 'ordinary':
        return question
    if condition == 'full_contract':
        return f'{question}\n\n[SPORA_UI_CONTRACT]\n{ui_model_instructions()}'
    compact = (
        f'{question}\n\n'
        '普通问答只用文字。确实需要可点击界面时，输出一个 spora-ui 代码块。'
        f'块内是 JSON 对象，format 必须为 {FORMAT}，root 是节点。'
        '节点有 id、type、props；col 包含 children，text 有 text 属性，button 有 label 属性。'
        '每个可点按钮有 actions 数组，动作对象有 id、kind（submit）、label、payload。'
        '只允许 text、button、col。不要用 HTML。'
    )
    if condition == 'compact_contract':
        return compact
    if condition == 'unrelated_example':
        example = {
            'format': FORMAT,
            'root': {
                'id': 'root',
                'type': 'col',
                'props': {'gap': 1},
                'children': [
                    {'id': 'question', 'type': 'text', 'props': {'text': '选择桌面主题。'}},
                    {
                        'id': 'light',
                        'type': 'button',
                        'props': {'label': '浅色'},
                        'actions': [{
                            'id': 'light-action',
                            'kind': 'submit',
                            'label': '浅色',
                            'payload': {'choice': 'light'},
                        }],
                    },
                    {
                        'id': 'dark', 'type': 'button', 'props': {'label': '深色'},
                        'actions': [{'id': 'dark-action', 'kind': 'submit',
                                     'label': '深色', 'payload': {'choice': 'dark'}}],
                    },
                ],
            },
        }
        return (
            compact + '\n以下是另一件事的格式示例，不要照抄其内容。\n```spora-ui\n'
            + json.dumps(example, ensure_ascii=False, separators=(',', ':'))
            + '\n```'
        )
    raise ValueError(f'Unknown prompt condition: {condition}')


def assess(raw, condition, choices):
    strict_catalog = {'catalog': MINIMAL_CATALOG} if condition in CONDITIONS[2:] else {}
    parts = extract_generative_ui(raw, **strict_catalog)
    bare_spec, bare_error = None, None
    if parts.spec is None and raw.lstrip().startswith('{'):
        try:
            bare_spec = parse_generative_ui_json(raw, **strict_catalog)
        except GenerativeUIError as error:
            bare_error = str(error)
    inspected = parts.spec or bare_spec
    actions = []
    stack = [inspected.root] if inspected else []
    while stack:
        node = stack.pop()
        stack.extend(reversed(node.children))
        if node.type == 'button':
            actions.extend((node.props['label'], action.payload) for action in node.actions
                           if action.kind == 'submit' and action.payload)
    labels = [label for label, _ in actions]
    values = {json.dumps(value, sort_keys=True, ensure_ascii=False) for _, value in actions}
    choices_complete = bool(choices) and sorted(labels) == sorted(choices) and len(values) == len(choices)
    return {
        'ui_valid': parts.spec is not None,
        'ui_error': parts.error,
        'bare_ui_valid': bare_spec is not None,
        'bare_ui_error': bare_error,
        'action_labels': labels,
        'choices_complete': choices_complete,
        'task_pass': bool(parts.spec and choices_complete) if choices else raw.strip() in {'12', '十二'},
    }


@torch.inference_mode()
def generate(model, tokenizer, prompt, *, max_new_tokens):
    inputs = closed_think_inputs(tokenizer, prompt, 'cuda')
    torch.manual_seed(SEED)
    started = perf_counter()
    sequence = model.generate(
        **inputs,
        use_cache=True,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    torch.cuda.synchronize()
    tokens = sequence[0, inputs['input_ids'].shape[1]:].tolist()
    return (tokenizer.decode(tokens, skip_special_tokens=True).strip(), perf_counter() - started,
            len(tokens), bool(tokens and tokens[-1] == tokenizer.eos_token_id))


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Base model digest mismatch')
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL,
        local_files_only=True,
        trust_remote_code=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.float16,
        attn_implementation='sdpa',
    ).to('cuda').eval()
    model.requires_grad_(False)
    rows = []
    for case in QUESTIONS:
        for condition in CONDITIONS:
            raw, seconds, token_count, ended = generate(
                model,
                tokenizer,
                prompt_for(case['question'], condition),
                max_new_tokens=args.max_new_tokens,
            )
            assessment = assess(raw, condition, case['choices'])
            rows.append({
                'case': case['id'],
                'question': case['question'],
                'expected_choices': case['choices'],
                'condition': condition,
                'raw_answer': raw,
                **assessment,
                'generated_tokens': token_count,
                'ended_with_eos': ended,
                'seconds': seconds,
            })
            print(json.dumps({
                'case': case['id'],
                'condition': condition,
                'ui_valid': assessment['ui_valid'],
                'task_pass': assessment['task_pass'],
                'tokens': token_count,
            }, ensure_ascii=False), flush=True)
    result = {
        'format': 'spora-generative-ui-generation-audit-v2',
        'model': str(MODEL),
        'model_sha256': sha(MODEL / 'model.safetensors'),
        'script_sha256': sha(Path(__file__)),
        'max_new_tokens': args.max_new_tokens,
        'conditions': CONDITIONS,
        'rows': rows,
        'summary': {
            condition: {key: sum(row[key] for row in rows if row['condition'] == condition)
                        for key in ('ui_valid', 'bare_ui_valid', 'choices_complete', 'task_pass')}
            for condition in CONDITIONS
        },
        'training': False,
        'prompt_assistance_is_not_learning': True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
        file.write('\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--max-new-tokens', type=int, default=192)
    options = parser.parse_args()
    run(options)
