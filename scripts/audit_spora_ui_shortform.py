"""Probe explicit layout, button labels and action codes without repairing model output."""

import argparse
import json
from pathlib import Path

from spora.generative_ui_protocol import FORMAT, parse_generative_ui
from spora.generative_ui_terminal import render_terminal_ui


CASES = (
    ('给笔记做两个可点击的按钮，一个叫置顶，一个叫加锁。', [('置顶', 'pin'), ('加锁', 'lock')]),
    ('我想对照片执行两个操作，给我裁剪和旋转两个按钮。', [('裁剪', 'crop'), ('旋转', 'rotate')]),
    ('只用数字回答，7加5等于多少？', []),
    ('把旋转和加锁两个按钮竖排放好。', [('旋转', 'rotate'), ('加锁', 'lock')]),
    ('横排显示裁剪、置顶两个按钮。', [('裁剪', 'crop'), ('置顶', 'pin')]),
    ('只用数字回答，20减8等于多少？', []),
)
LAYOUTS = (None, None, None, 'col', 'row', None)
TRANSFER = (
    ('explicit', '横排放两个按钮，先加锁，后裁剪。', [('加锁', 'lock'), ('裁剪', 'crop')], 'row'),
    ('explicit', '竖排放两个按钮，先置顶，后旋转。', [('置顶', 'pin'), ('旋转', 'rotate')], 'col'),
    ('natural', '给我两个并排的按钮，一个用来锁住这张图，一个用来剪掉多余的边。',
     [('加锁', 'lock'), ('裁剪', 'crop')], 'row'),
    ('natural', '给这条图片笔记做两个上下排列的按钮，上面那个让它排在最前，下面那个把图转个方向。',
     [('置顶', 'pin'), ('旋转', 'rotate')], 'col'),
    ('text', '这张照片旋转三次，再旋转九次。一共转几次？只写数字。', [], None),
    ('text', '已经加锁的笔记有十五条，去掉三条，还剩几条？只写数字。', [], None),
)
PROMPT = """普通问题直接回答。需要按钮时只输出 JSON 数组，第一项是布局 row（横排）或 col（竖排），随后每项是[按钮文字,动作码]。
例如选择桌面主题时输出 ["col",["浅色","light"],["深色","dark"]]。
动作目录：旋转 rotate，置顶 pin，裁剪 crop，加锁 lock。
"""


def decode(raw):
    data = json.loads(raw)
    if not isinstance(data, list) or len(data) < 2 or data[0] not in ('col', 'row'):
        raise ValueError('Invalid layout')
    children = []
    for item in data[1:]:
        if not isinstance(item, list) or len(item) != 2 or not all(isinstance(x, str) for x in item):
            raise ValueError('Invalid button')
        label, intent = item
        if intent not in ('rotate', 'pin', 'crop', 'lock'):
            raise ValueError('Unknown action')
        children.append(dict(id=intent, type='button', props=dict(label=label),
                             actions=[dict(id='do-' + intent, kind='submit', label=label,
                                           payload=dict(intent=intent))]))
    return parse_generative_ui(dict(format=FORMAT, root=dict(id='root', type=data[0], children=children)))


def assess(raw, expected, layout):
    if not expected:
        return dict(passed=raw.strip() == '12')
    try:
        spec = decode(raw)
    except (ValueError, RecursionError) as error:
        return dict(valid=False, passed=False, error=str(error))
    actual = [(n.props['label'], n.actions[0].payload['intent']) for n in spec.root.children]
    return dict(valid=True, layout=spec.root.type, controls=actual, rendered=render_terminal_ui(spec),
                passed=actual == expected and layout in (None, spec.root.type))


def review_mixed(raw, expected, layout):
    """Offline diagnostic only. Never execute controls found in prose."""
    lines = [line.strip() for line in raw.splitlines() if line.lstrip().startswith('[')]
    if not expected or len(lines) != 1:
        return dict(passed=False)
    result = assess(lines[0], expected, layout)
    if result['passed']:
        from spora.generative_ui_protocol import find_declared_action, validate_action_interaction
        spec = decode(lines[0])
        for _, intent in expected:
            action = find_declared_action(spec, intent, 'do-' + intent)
            validate_action_interaction(action, None)
            if action.payload != {'intent': intent}:
                raise ValueError('Action mismatch')
    return result


def prompt_for(question, condition):
    if condition == 'direct':
        return PROMPT + question
    if condition == 'examples':
        return (PROMPT + '请求：横排显示浅色、深色两个按钮。\n结果：["row",["浅色","light"],["深色","dark"]]'
                + '\n请求：只用数字回答，3乘5等于多少？\n结果：15'
                + '\n请求：竖排显示深色、浅色两个按钮。\n结果：["col",["深色","dark"],["浅色","light"]]'
                + '\n请求：' + question + '\n结果：')
    raise ValueError('Unknown condition')


def run(output, condition, budget, transfer=False):
    if output.exists():
        raise FileExistsError(output)
    from scripts import audit_spora_generative_ui_generation as g
    if g.sha(g.MODEL / 'model.safetensors') != g.WEIGHT_SHA:
        raise ValueError('Base model digest mismatch')
    tokenizer = g.AutoTokenizer.from_pretrained(g.MODEL, local_files_only=True)
    model = g.AutoModelForCausalLM.from_pretrained(
        g.MODEL, local_files_only=True, dtype=g.torch.float16, attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)
    rows = []
    cases = TRANSFER if transfer else [('development', q, e, layout)
                                       for (q, e), layout in zip(CASES, LAYOUTS, strict=True)]
    for group, question, expected, layout in cases:
        raw, seconds, tokens, ended = g.generate(
            model, tokenizer, prompt_for(question, condition), max_new_tokens=budget)
        result = assess(raw, expected, layout)
        rows.append(dict(group=group, question=question, raw=raw, seconds=seconds, tokens=tokens, ended=ended,
                         expected=expected, expected_layout=layout, result=result,
                         mixed=review_mixed(raw, expected, layout)))
        print(result, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(dict(format='spora-ui-shortform-v1', synthetic=True, base_sha256=g.WEIGHT_SHA,
                       script_sha256=g.sha(Path(__file__)), prompt=prompt_for('{question}', condition),
                       condition=condition, budget=budget, rows=rows),
                  file, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--condition', choices=('direct', 'examples'), default='direct')
    parser.add_argument('--budget', type=int, default=384)
    parser.add_argument('--transfer', action='store_true')
    args = parser.parse_args()
    run(args.output, args.condition, args.budget, args.transfer)
