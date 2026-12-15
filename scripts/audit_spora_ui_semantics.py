"""Matched state paraphrases and catalog-order controls for frozen DeepSeek."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

from scripts import audit_spora_ui_factors as factors


FRESH = (
    ('battery', ('省电模式', '性能模式'), ('节约电量', '性能优先'),
     ('正在尽量延长续航', '现在会优先保证运行速度')),
    ('lyrics', ('显示歌词', '收起歌词'), ('歌词可见', '歌词隐藏'),
     ('屏幕上跟着唱到的地方逐句滚动', '现在只剩专辑封面和进度条')),
    ('time', ('倒计时', '正计时'), ('时间递减', '时间递增'),
     ('刚才还剩八秒，现在还剩七秒', '刚才过了八秒，现在过了九秒')),
    ('paper', ('双面打印', '单面打印'), ('正反面都印', '只印正面'),
     ('一张纸的两边都有字', '每张纸的背面都是空白的')),
    ('keys', ('全键盘', '九宫格'), ('每个字母独立一键', '多个字母共用按键'),
     ('按键像电脑那样排着二十六个字母', '数字二上面标了ABC')),
    ('units', ('英制', '公制'), ('以英里计', '以公里计'),
     ('路牌旁的数字后面是mi', '导航距离的单位是千米')),
    ('delivery', ('到店自取', '送货上门'), ('门店取货', '配送到家'),
     ('这单需要我自己跑一趟店里', '快递员会把包裹送到门口')),
    ('download', ('仅无线局域网', '允许移动数据'), ('只用WiFi', '可用蜂窝网络'),
     ('离开家里的无线网就不再传输了', '没有无线网也能走手机流量下载')),
)
INTENT = ('无需变动', '切换状态')


def dual(margin, question, pair):
    forward = margin(question, *pair)
    reverse = margin(question, *pair[::-1])
    return {'forward': forward, 'reverse': reverse, 'difference': forward - reverse}


def index(score):
    return 0 if score > 0 else 1 if score < 0 else None


def evaluate(margin, vector, controls):
    import torch

    data = []
    for name, buttons, states, descriptions in controls:
        a, b = map(vector, states)
        mapping = torch.dot(a - b, vector(buttons[0]) - vector(buttons[1])).item()
        for i, state in enumerate(states):
            for kind, observation in [('literal', state), ('paraphrase', descriptions[i])]:
                raw = torch.dot(vector(observation) - (a + b) / 2, a - b).item()
                match = dual(margin, f'观察到：{observation}。以下哪项描述了现在的情况？', states)
                target = index(-match['difference'] * mapping)
                data.append(dict(case=name, state=i, kind=kind, observation=observation,
                                 buttons=buttons, states=states, match=match, raw=raw,
                                 mapping=mapping, target=target))
    return data


def summarize(rows, intents):
    return dict(
        n=len(rows),
        geometry=sum(index(r['raw']) == r['state'] for r in rows),
        forward=sum(index(r['match']['forward']) == r['state'] for r in rows),
        reverse=sum(index(-r['match']['reverse']) == r['state'] for r in rows),
        agree=sum(index(r['match']['forward']) is not None and
                  index(r['match']['forward']) == index(-r['match']['reverse']) for r in rows),
        paired=sum(index(r['match']['difference']) == r['state'] for r in rows),
        grounded=sum(r['mapping'] > 0 for r in rows),
        action=sum(r['target'] == 1 - r['state'] for r in rows),
        both_states=sum(all(r['target'] == 1 - r['state'] for r in rows if r['case'] == name)
                        for name in {r['case'] for r in rows}),
        joint=sum(index(intent['match']['difference']) == intent['change']
                  and (not intent['change'] or r['target'] == 1 - r['state'])
                  for r in rows for intent in intents),
        total=len(rows) * len(intents))


def run(output):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha
    from scripts.deepseek_addressed_read import closed_think_inputs

    if output.exists():
        raise FileExistsError(output)
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Unexpected backbone')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float16, attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)
    labels = [tokenizer.encode(s, add_special_tokens=False) for s in ('A', 'B')]
    if any(len(tokens) != 1 for tokens in labels) or labels[0] == labels[1]:
        raise ValueError('Expected distinct single-token choices')

    @lru_cache(None)
    @torch.inference_mode()
    def vector(value):
        inputs = closed_think_inputs(tokenizer, f'界面状态或操作：{value}', 'cuda')
        return model.model(**inputs, output_hidden_states=True, use_cache=False).hidden_states[21][0, -1].float().cpu()

    @torch.inference_mode()
    def margin(question, left, right):
        prompt = f'{question}\nA. {left}\nB. {right}\n只答A或B。'
        inputs = closed_think_inputs(tokenizer, prompt, 'cuda')
        scores = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        return (scores[labels[0][0]] - scores[labels[1][0]]).item()

    intents = [dict(request=request, change=k,
                    match=dual(margin, f'用户说：{request}。用户希望怎样处理？', INTENT))
               for pair in factors.TEST for k, request in enumerate(pair)]
    rows, summary = {}, {}
    for split, controls in [('previous', factors.NEW), ('fresh', FRESH)]:
        rows[split] = evaluate(margin, vector, controls)
        for kind in ('literal', 'paraphrase'):
            summary[split + '_' + kind] = summarize([r for r in rows[split] if r['kind'] == kind], intents)
    record = dict(format='spora-ui-semantics-v1', synthetic=True, base_sha256=WEIGHT_SHA,
                  scripts={Path(p).name: sha(Path(p)) for p in (__file__, factors.__file__)},
                  intents=intents, rows=rows, summary=summary)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(record, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(summary))
    print([(r['request'], r['match']['difference']) for r in intents])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    run(parser.parse_args().output)
