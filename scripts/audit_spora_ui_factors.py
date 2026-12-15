"""Factor synthetic UI revisions into observation, change intent and action grounding."""

import argparse
import json
from pathlib import Path

from scripts import audit_spora_ui_wording as wording


transition = wording.transition
probe = transition.host.experiment.probe
TRAIN = (
    ('不要改，维持当前状态。', '给我一个能切换当前状态的按钮。'),
    ('先保持原样就好。', '改成相反的设置。'),
    ('现在这样就行，不用操作。', '我想换一下，给个操作键。'),
    ('请保留现状。', '让我点一下切换到另一个模式。'),
)
TEST = (
    ('照旧吧，别动它。', '我需要一个切换键。'),
    ('就按目前的来，不必再调。', '放个控件让我改到另一种状态吧。'),
    ('先别换，留着这个设置。', '我想反过来，能给个选项吗？'),
)
# Each pair of observations describes the two catalog states in different words.
NEW = (
    ('repeat', ('单曲循环', '顺序播放'), ('循环当前歌曲', '逐首播放'),
     ('这首唱完还是这一首', '播完会自动接下一首')),
    ('sort', ('最早优先', '最新优先'), ('旧内容在前', '新内容在前'),
     ('排头的是第一天的记录', '刚发的帖子排在开头')),
    ('drawer', ('打开侧栏', '关闭侧栏'), ('侧栏已展开', '侧栏已收起'),
     ('左边那栏露出来了', '左侧那一栏看不见了')),
    ('backup', ('暂停备份', '继续备份'), ('备份已暂停', '备份进行中'),
     ('副本写到一半停住了', '文件还在往备用盘传')),
    ('pin', ('解除固定', '固定窗口'), ('窗口不置顶', '窗口置顶'),
     ('别的窗口能盖住它', '它一直浮在最上面')),
    ('language', ('切到英文', '切到中文'), ('英语界面', '汉语界面'),
     ('菜单上写着 Settings', '菜单上写着设置')),
    ('zoom', ('实际大小', '适应页面'), ('原尺寸显示', '整页显示'),
     ('按百分之百的比例展示', '一页正好全都装在屏幕里')),
    ('clock', ('十二小时制', '二十四小时制'), ('上下午计时', '全天连续计时'),
     ('时间写作下午三点', '时间写作十五点')),
)


def cases():
    for i, (buttons, states) in enumerate(transition.TRAIN_STATES):
        yield from expand('train', str(i), buttons, states, states, TRAIN)
    for name, buttons, states in wording.CONTROLS:
        yield from expand('dev', name, buttons, states, states, TEST)
    for name, buttons, states, observations in NEW:
        yield from expand('new', name, buttons, states, observations, TEST)
    for row in probe.requests('fresh', transition.host.experiment.FRESH):
        name = row['case'].split('-')[0]
        if name not in transition.host.STATES or row['expected'] == probe.TEXT:
            continue
        for applied in (False, True):
            for index, status in enumerate(transition.host.STATES[name]):
                outcome = '生效' if applied else '未生效'
                yield dict(split='history', case=row['case'], states=transition.host.STATES[name],
                           buttons=tuple(row['buttons']), observation=status, state=index,
                           previous=f"上次按了{row['expected']}，操作{outcome}。",
                           request=TRAIN[0][1], change=True, expected=row['buttons'][1-index])


def expand(split, name, buttons, states, observations, phrases):
    for i, observation in enumerate(observations):
        for j, pair in enumerate(phrases):
            for k, request in enumerate(pair):
                yield dict(split=split, case=name, states=states, observation=observation, state=i,
                           buttons=buttons[::-1] if j % 2 else buttons,
                           request=request, previous='', change=bool(k),
                           expected=buttons[1-i] if k else probe.TEXT)


def full(row):
    return f"{row['previous']}现在{row['observation']}。{row['request']}"


def score(rows, encode):
    import torch
    from scripts.deepseek_spora_ttt_state_separability_audit import fit_ridge

    def vector(value):
        return encode(f'界面状态或操作：{value}')

    def difference(pair):
        return vector(pair[0]) - vector(pair[1])

    def align(value, pair):
        center = (vector(pair[0]) + vector(pair[1])) / 2
        return torch.dot(vector(value) - center, difference(pair)).item()

    def select(pair, margin):
        return pair[0 if margin > 0 else 1] if margin else None

    def classify(values, labels):
        features = torch.stack([encode(f'用户要求：{text}') for text in values])
        train = [i for i, r in enumerate(rows) if r['split'] == 'train']
        return fit_ridge(features[train], torch.tensor([labels[i] for i in train]),
                         features, probe.RIDGE).tolist()

    labels = [1 if r['change'] else -1 for r in rows]
    isolated = classify([r['request'] for r in rows], labels)
    combined = classify([full(r) for r in rows], labels)
    direct_rows = [dict(r, question=full(r)) for r in rows]
    direct_features = torch.stack([torch.stack([encode(p) for p in probe.prompts(r)]) for r in direct_rows])
    direct = probe.predict(direct_features, direct_rows)
    results = []
    for row, mode, mixed, baseline in zip(rows, isolated, combined, direct, strict=True):
        states, buttons = row['states'], row['buttons']
        observed = align(row['observation'], states)
        history = align(full(row), states)
        # Compare the direction of both state changes with both button effects.
        mapping = torch.dot(difference(states), difference(buttons)).item()
        action = select(buttons, -observed * mapping)
        choice = action if mode > 0 else probe.TEXT if mode < 0 else None
        results.append(dict(row, observed=observed, history=history, mapping=mapping,
                            intent=mode, mixed=mixed, action=action, choice=choice,
                            direct=baseline['choice']))
    return results


def metrics(rows):
    change = [r for r in rows if r['change']]
    keep = [r for r in rows if not r['change']]
    def matches(row, key):
        return row[key] * (1 - 2 * row['state']) > 0

    return dict(n=len(rows), change=len(change), keep=len(keep),
                current=sum(matches(r, 'observed') for r in rows),
                current_full=sum(matches(r, 'history') for r in rows),
                intent=sum(r['intent'] * (1 if r['change'] else -1) > 0 for r in rows),
                intent_full=sum(r['mixed'] * (1 if r['change'] else -1) > 0 for r in rows),
                mapping=sum(r['mapping'] * (1 - 2 * r['state']) *
                            (1 if r['buttons'][1] == r['expected'] else -1) > 0 for r in change),
                action=sum(r['action'] == r['expected'] for r in change),
                changed=sum(r['choice'] == r['expected'] for r in change),
                retained=sum(r['choice'] == probe.TEXT for r in keep),
                direct=sum(r['direct'] == r['expected'] for r in rows),
                factored=sum(r['choice'] == r['expected'] for r in rows))


def run(output):
    import torch
    from functools import lru_cache
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha, AutoModelForCausalLM, AutoTokenizer
    from scripts.deepseek_addressed_read import closed_think_inputs

    if output.exists():
        raise FileExistsError(output)
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Unexpected backbone')
    rows = list(cases())
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float16, attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)

    @lru_cache(None)
    def encode(text):
        inputs = closed_think_inputs(tokenizer, text, 'cuda')
        with torch.inference_mode():
            states = model.model(**inputs, output_hidden_states=True, use_cache=False).hidden_states
            return states[21][0, -1].float().cpu()

    results = score(rows, encode)
    swapped = score([dict(r, buttons=r['buttons'][::-1], states=r['states'][::-1],
                          state=1-r['state']) if r['split'] != 'train' else r for r in rows], encode)
    if any(a[key] != b[key] for a, b in zip(results, swapped, strict=True)
           for key in ('choice', 'direct', 'action')):
        raise ValueError('Choices changed with catalog order')
    summary = {split: metrics([r for r in results if r['split'] == split])
               for split in ('train', 'dev', 'new', 'history')}
    record = dict(format='spora-ui-factors-v1', synthetic=True, base_sha256=WEIGHT_SHA,
                  scripts={Path(p).name: sha(Path(p)) for p in
                           (__file__, wording.__file__, transition.__file__, probe.__file__)},
                  layer=21, rows=results, summary=summary)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(record, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    run(parser.parse_args().output)
