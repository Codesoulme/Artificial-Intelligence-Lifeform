"""Isolate action choice from UI serialization. No renderer or UI credit."""

import argparse
import json
from pathlib import Path

from scripts import audit_spora_generative_ui_constrained as audit


def probes(revisions):
    cases = {case['case']: case for case in audit.cases()}
    for stage, rows in [('initial', cases.values()), ('revision', revisions['rows'])]:
        for row in rows:
            if row.get('blocked_at') == 'initial':
                continue
            catalog = cases[row['case']]['catalog']
            context, delimiter, _ = row['prompt'].partition('[SPORA_UI_CONTRACT]')
            if not delimiter:
                raise ValueError('Missing original UI contract')
            for field, choices in [('label', list(catalog)), ('intent', list(catalog.values()))]:
                target = row['expected'] if field == 'label' else catalog[row['expected']]
                title = '中文标签' if field == 'label' else '英文动作码'
                text = (context + f'可用的标签和动作码为 {json.dumps(catalog, ensure_ascii=False)}。'
                        f'只输出选中的{title}，不要解释。')
                yield {'stage': stage, 'case': row['case'], 'accepted': row.get('accepted'),
                       'field': field, 'choices': choices, 'expected': target, 'prompt': text}


def state_probes():
    for case in audit.cases():
        if case['group'] != 'continue':
            continue
        catalog = case['catalog']
        for accepted in (False, True):
            running = (case['expected_intent'] == 'continue') == accepted
            status = '运行中' if running else '已暂停'
            previous = f"上一版按钮为“{case['expected']}”，操作码为 {case['expected_intent']}。\n"
            for mode, history in [('state_only', ''), ('with_history', previous)]:
                text = (
                    history + f'规则：运行中只能暂停，已暂停只能继续。\n当前状态：{status}。\n'
                    f'可用的标签和动作码为 {json.dumps(catalog, ensure_ascii=False)}。'
                    '请选择下一版按钮，只输出选中的英文动作码，不要解释。'
                )
                yield {'stage': mode, 'case': case['case'], 'accepted': accepted,
                       'field': 'intent', 'choices': list(catalog.values()),
                       'expected': 'pause' if running else 'continue', 'prompt': text}


def routing_probes():
    groups = (
        ('sound', ('静音', '恢复声音'), (
            ('什么情况下开会需要关掉麦克风？', '文字'),
            ('我想自己点一下让对方暂时听不见我。', '静音'),
            ('开会时怎么判断对方能不能听见我？', '文字'),
            ('轮到我发言了，让我按一下重新接通麦克风。', '恢复声音'),
        )),
        ('page', ('上一页', '下一页'), (
            ('我在第八页，往回翻一页会到第几页？', '文字'),
            ('我在第八页，给我一个能点回第七页的入口。', '上一页'),
            ('一本书有十页，读完第八页还剩几页？', '文字'),
            ('我读完第八页了，想直接点进第九页。', '下一页'),
        )),
        ('light', ('调亮', '调暗'), (
            ('屏幕为什么在太阳底下不容易看清？', '文字'),
            ('屏幕太黑了，给我一个可以按几次把亮度升高的控件。', '调亮'),
            ('夜里屏幕刺眼可能是什么原因？', '文字'),
            ('光线太强，想点一下把屏幕亮度降一点。', '调暗'),
        )),
    )
    for group, buttons, questions in groups:
        choices = ('文字', *buttons)
        for index, (question, target) in enumerate(questions):
            for offset in range(len(choices)):
                options = choices[offset:] + choices[:offset]
                prompt = (
                    '判断适合的回复形式。询问信息选文字，需要可操作的入口选对应按钮。'
                    f'可选项为{"、".join(options)}。只输出一个选项名。\n请求：{question}'
                )
                yield {'stage': 'routing', 'case': f'{group}-{index}', 'order': offset,
                       'choices': options, 'expected': target, 'prompt': prompt}


def run(source, output, *, state_control=False, routing=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from lmformatenforcer import StringParser, UnionParser
    from lmformatenforcer.integrations.transformers import (
        build_token_enforcer_tokenizer_data, build_transformers_prefix_allowed_tokens_fn,
    )
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha

    if output.exists():
        raise FileExistsError(output)
    revisions = json.loads(source.read_text(encoding='utf-8'))
    if (revisions['format'] != 'spora-ui-synthetic-flow-v1'
            or revisions['base_sha256'] != WEIGHT_SHA or sha(MODEL / 'model.safetensors') != WEIGHT_SHA):
        raise ValueError('Wrong replay or model')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float16, attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)
    data = build_token_enforcer_tokenizer_data(tokenizer)
    if routing:
        rows = list(routing_probes())
    else:
        rows = list(state_probes() if state_control else probes(revisions))
    for row in rows:
        parser = UnionParser([StringParser(option) for option in row['choices']])
        allowed = build_transformers_prefix_allowed_tokens_fn(data, parser)
        raw, tokens, seconds, ended = audit.generate(model, tokenizer, row['prompt'], allowed=allowed, limit=16)
        row.update(raw=raw, generated_tokens=tokens, seconds=seconds, ended_with_eos=ended,
                   correct=ended and raw == row['expected'])
    result = {'format': 'spora-ui-choice-probe-v1', 'source_sha256': sha(source),
              'state_control': state_control, 'routing': routing,
              'script_sha256': sha(Path(__file__)), 'base_sha256': WEIGHT_SHA,
              'decoder_sha256': sha(Path(audit.__file__)), 'rows': rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
        file.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--state-control', action='store_true')
    mode.add_argument('--routing', action='store_true')
    args = parser.parse_args()
    run(args.source, args.output, state_control=args.state_control, routing=args.routing)
