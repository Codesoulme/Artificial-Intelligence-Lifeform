"""Compare isolated pre-generation UI readouts with direct catalog selection."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from scripts import audit_spora_ui_choice as choice


# Two information requests, then one request per action. Remove punctuation
# from all readout inputs to avoid a shortcut from question marks.
TRAIN = (
    ('music', '播放', '停止', '解释一下播放键有什么用', '按停止按钮会删掉歌吗',
     '给我一个能让音乐响起来的按钮', '我想自己按一下让这首歌停下来'),
    ('map', '放大', '缩小', '地图放大后比例尺怎么变', '请说明缩小和拉远的关系',
     '能给个让我把地图看得更大的入口吗', '我需要一个缩小地图的控件'),
    ('order', '升序', '降序', '按升序排列是什么意思', '告诉我降序按钮会把哪个数放开头',
     '显示一个从小到大排列的选项', '能让我直接点选把大数排在前面吗'),
    ('mail', '标为已读', '标为未读', '为什么邮件点开后就显示已读', '未读和未回复有什么区别',
     '我要一个去掉未读标记的开关', '请给我把邮件改回未读的操作入口'),
    ('photo', '左转', '右转', '点一下左转会转几度', '解释图片向右旋转的效果',
     '让我能点一下把照片逆时针转过去', '可否提供一个顺时针转图的按钮'),
    ('cart', '增加', '减少', '购物车增加数量后总价怎么算', '我想知道减号按钮的用途',
     '能让我自己选一下再加一件吗', '显示一个让我少买一件的选项'),
    ('window', '展开', '收起', '说说展开详情会看到什么', '收起按钮为什么变灰了',
     '能否让我直接打开折叠内容', '我希望有个可以把详情折起来的地方'),
    ('timer', '开始计时', '结束计时', '开始计时按钮在哪里', '结束后为什么还有记录',
     '让我在这里启动秒表', '给一个可以停表的键'),
)
HOLDOUT = (
    ('calendar', '前一天', '后一天', '讲讲按前一天会不会跨月', '点后一天是往未来走吗',
     '这里能放一个退回昨天的快捷键吗', '我需要在这里直接跳到明天'),
    ('caption', '显示字幕', '隐藏字幕', '开字幕对学习有帮助吗', '请介绍隐藏字幕这个按钮',
     '能把让对白出现在画面上的开关摆出来吗', '给个选项让我把画面里的字关掉'),
    ('temperature', '升温', '降温', '按升温按钮会更耗电吗', '我想弄懂制冷时怎么降温',
     '屋里有点冷，可以给个调高一度的键吗', '让我在这儿把空调温度往下调一格'),
    ('edit', '撤销', '重做', '解释撤销按钮和删除键的差别', '重做会把刚才撤掉的内容还原吗',
     '能提供一个退回上次编辑前的选项吗', '刚撤回的那一笔我还想要，让我点一下恢复'),
)
TEXT = '文字'
LAYERS = (14, 21, 28)
RIDGE = 0.1


def requests(split, groups):
    for group, left, right, q1, q2, q3, q4 in groups:
        for i, (question, target) in enumerate(zip((q1, q2, q3, q4), (TEXT, TEXT, left, right))):
            yield {'split': split, 'case': f'{group}-{i}', 'question': question,
                   'buttons': [left, right], 'expected': target}


def dataset():
    rows = list(requests('train', TRAIN))
    for old in choice.routing_probes():
        if old['order'] == 0:
            rows.append({'split': 'old', 'case': old['case'], 'question': old['prompt'].split('请求：')[-1],
                         'buttons': list(old['choices'][1:]), 'expected': old['expected']})
    rows.extend(requests('new', HOLDOUT))
    if len({r['question'] for r in rows}) != len(rows) or len({r['case'] for r in rows}) != len(rows):
        raise ValueError('Duplicate request')
    return rows


def normalize(text):
    return text.translate(str.maketrans('', '', '，。！？、,.!? '))


def prompts(row):
    question = normalize(row['question'])
    yield f'请求：{question}\n需要文字解释还是交互控件？'
    for label in row['buttons']:
        yield f'请求：{question}\n按钮：{label}\n这个按钮符合请求吗？'


def predict(features, rows):
    import torch
    from scripts.deepseek_spora_ttt_state_separability_audit import fit_ridge

    train = [i for i, row in enumerate(rows) if row['split'] == 'train']
    actions = [i for i in train if rows[i]['expected'] != TEXT]
    mode = features[:, 0]
    delta = features[:, 1] - features[:, 2]
    mode_y = torch.tensor([1 if rows[i]['expected'] != TEXT else -1 for i in train])
    action_y = torch.tensor([1 if rows[i]['expected'] == rows[i]['buttons'][0] else -1 for i in actions])
    mode_scores = fit_ridge(mode[train], mode_y, mode, RIDGE)
    # Both orders have opposite signed targets. A tie must abstain.
    action_scores = fit_ridge(torch.cat([delta[actions], -delta[actions]]),
                              torch.cat([action_y, -action_y]), delta, RIDGE)
    return [decision(row['buttons'], m, a) for row, m, a in zip(
        rows, mode_scores.tolist(), action_scores.tolist(), strict=True)]


def decision(buttons, mode, action):
    selected = buttons[0 if action > 0 else 1] if action else None
    return {'mode_score': mode, 'action_score': action, 'action': selected,
            'choice': selected if mode > 0 else TEXT}


def lexical(rows):
    import torch

    def counts(text):
        q = normalize(text)
        return Counter(list(q) + [q[i:i+2] for i in range(len(q)-1)])

    vocab = sorted({word for r in rows if r['split'] == 'train' for word in counts(r['question'])})
    features = torch.tensor([[counts(r['question'])[w] for w in vocab] for r in rows]).float()
    mode = predict(torch.stack([features, features, features], dim=1), rows)
    for r, m in zip(rows, mode, strict=True):
        q = counts(r['question'])
        left, right = [sum((counts(label) & q).values()) for label in r['buttons']]
        yield decision(r['buttons'], m['mode_score'], left - right)


def capture(model, tokenizer, rows):
    import torch
    from scripts.deepseek_addressed_read import closed_think_inputs

    vectors = []
    with torch.inference_mode():
        for row in rows:
            for text in prompts(row):
                inputs = closed_think_inputs(tokenizer, text, 'cuda')
                states = model.model(**inputs, output_hidden_states=True, use_cache=False).hidden_states
                vectors.append(torch.stack([states[layer][0, -1] for layer in LAYERS]).float().cpu())
    return torch.stack(vectors).reshape(len(rows), 3, len(LAYERS), -1)


def summarize(rows, results):
    summary = {}
    for split in ('old', 'new'):
        pairs = [(r, p) for r, p in zip(rows, results, strict=True) if r['split'] == split]
        info = [p for r, p in pairs if r['expected'] == TEXT]
        actions = [(r, p) for r, p in pairs if r['expected'] != TEXT]
        summary[split] = {
            'requests': len(pairs),
            'text_correct': sum(p['choice'] == TEXT for p in info),
            'ui_detected': sum(p['mode_score'] > 0 for _, p in actions),
            'action_alone': sum(r['expected'] == p['action'] for r, p in actions),
            'joint_correct': sum(r['expected'] == p['choice'] for r, p in pairs),
        }
    return summary


def run(output):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha
    from scripts import deepseek_spora_ttt_state_separability_audit as ridge
    from scripts import deepseek_addressed_read as reader

    if output.exists():
        raise FileExistsError(output)
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Unexpected backbone')
    rows = dataset()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float16, attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)
    started = perf_counter()
    vectors = capture(model, tokenizer, rows)
    seconds = perf_counter() - started
    results = {'lexical': list(lexical(rows))}
    for index, layer in enumerate(LAYERS):
        results[str(layer)] = predict(vectors[:, :, index], rows)
    summary = {name: summarize(rows, scores) for name, scores in results.items()}
    record = {'format': 'spora-ui-readout-v1', 'base_sha256': WEIGHT_SHA,
              'scripts': {Path(p).name: sha(Path(p)) for p in
                          (__file__, choice.__file__, reader.__file__, ridge.__file__)},
              'inputs_sha256': sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest(),
              'layers': LAYERS, 'primary': 21, 'ridge': RIDGE, 'capture_seconds': seconds,
              'rows': rows, 'results': results, 'summary': summary,
              'scope': 'Synthetic readout. No execution, free generation or persisted training.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(record, file, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps(summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    run(parser.parse_args().output)
