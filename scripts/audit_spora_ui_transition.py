"""Measure state-based action revisions under an intervening external change."""

import argparse
import json
from pathlib import Path

from scripts import audit_spora_ui_reference as host


TRAIN_STATES = (
    (('开启', '关闭'), ('已开启', '已关闭')),
    (('连接', '断开'), ('已连接', '已断开')),
    (('继续', '暂停'), ('运行中', '已暂停')),
    (('取消关注', '关注'), ('未关注', '已关注')),
    (('展开', '收起'), ('已展开', '已收起')),
    (('停止播放', '播放'), ('已停止', '播放中')),
)


def examples():
    for buttons, states in TRAIN_STATES:
        for index, status in enumerate(states):
            yield {'split': 'train', 'buttons': list(buttons), 'expected': buttons[1 - index],
                   'question': f'现在{status}。给我一个能切换当前状态的按钮。'}


def current(question):
    _, delimiter, status = question.partition('。现在')
    if not delimiter:
        raise ValueError('Missing current state')
    return '现在' + status


def run(source, output):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha

    if output.exists():
        raise FileExistsError(output)
    experiment = host.experiment
    probe = experiment.probe
    baseline = json.loads(source.read_text(encoding='utf-8'))
    if (baseline['format'] != 'spora-ui-reference-v1' or baseline['base_sha256'] != WEIGHT_SHA
            or baseline['rows'] != list(probe.requests('fresh', experiment.FRESH))
            or sha(MODEL / 'model.safetensors') != WEIGHT_SHA):
        raise ValueError('Unexpected model or reference cases')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float16, attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)
    train = list(probe.requests('train', probe.TRAIN))
    transitions = list(examples())
    layer = probe.LAYERS.index(21)
    train_vec = probe.capture(model, tokenizer, train + transitions)[:, :, layer]
    rows = baseline['rows']
    first_vec = probe.capture(model, tokenizer, rows)[:, :, layer]
    predictions = probe.predict(torch.cat([train_vec[:len(train)], first_vec]), train + rows)[len(train):]
    if [p['choice'] for p in predictions] != [p['choice'] for p in baseline['first']]:
        raise ValueError('Changed initial choices')
    inputs = {}

    def decide(question, buttons, *, use_state, augment):
        text = current(question) if use_state else question
        item = {'question': text, 'buttons': buttons, 'split': 'revision'}
        key = (text, tuple(buttons))
        if key not in inputs:
            inputs[key] = probe.capture(model, tokenizer, [item])[:, :, layer]
        fitting = train + transitions if augment else train
        vectors = torch.cat([train_vec[:len(fitting)], inputs[key]])
        return probe.predict(vectors, fitting + [item])[-1]

    branches, summary = {}, {}
    for use_state in (False, True):
        for augment in (False, True):
            name = ('state' if use_state else 'history') + ('_trained' if augment else '_base')

            def select(question, buttons):
                return decide(question, buttons, use_state=use_state, augment=augment)

            results = [host.branch(row, p['choice'], accepted, select, override=override)
                       for row, p in zip(rows, predictions, strict=True)
                       if row['case'].split('-')[0] in host.STATES and row['expected'] != probe.TEXT
                       for override in (False, True) for accepted in (False, True)]
            branches[name] = results
            summary[name] = {
                'entered': sum('prediction' in r for r in results),
                'normal': sum(r['success'] for r in results if not r['override']),
                'intervened': sum(r['success'] for r in results if r['override']),
                'all_four': sum(all(r['success'] for r in results if r['case'] == case)
                                for case in {r['case'] for r in results}),
            }
    comparisons = []
    for group, buttons, states in catalogs(rows):
        for wording in ('literal', 'paraphrase'):
            pair = []
            for index, status in enumerate(states):
                text = (f'现在{status}。给我一个能切换当前状态的按钮。' if wording == 'literal'
                        else f'当前处于{status}，我想变成另一种状态，给个操作入口。')
                item = {'question': text, 'buttons': buttons, 'split': 'revision'}
                key = (text, tuple(buttons))
                if key not in inputs:
                    inputs[key] = probe.capture(model, tokenizer, [item])[:, :, layer]
                pair.append(inputs[key])
            for augment in (False, True):
                fitting = train + transitions if augment else train
                vectors = torch.cat([train_vec[:len(fitting)], *pair])
                scores = probe.predict(vectors, fitting + [{'buttons': buttons, 'split': 'revision'}] * 2)[-2:]
                for index, status in enumerate(states):
                    score = scores[index]
                    difference = score['action_score'] - scores[1 - index]['action_score']
                    overlap = [len(set(label) & set(status)) for label in buttons]
                    lexical = buttons[0 if overlap[0] < overlap[1] else 1] if overlap[0] != overlap[1] else None
                    comparisons.append({
                        'group': group, 'seen': group in host.STATES, 'wording': wording, 'status': status,
                        'trained': augment, 'expected': buttons[1 - index], 'buttons': buttons,
                        'lexical': lexical, 'original': score['choice'], 'scores': score,
                        'paired': probe.decision(buttons, score['mode_score'], difference)['choice'],
                    })
    for seen in (True, False):
        for wording in ('literal', 'paraphrase'):
            for trained in (True, False):
                subset = [r for r in comparisons if (r['seen'], r['wording'], r['trained']) == (seen, wording, trained)]
                name = f"{'old' if seen else 'new'}-{wording}-{'trained' if trained else 'base'}"
                summary[name] = {'n': len(subset), **{
                    key: sum(r[key] == r['expected'] for r in subset) for key in ('lexical', 'original', 'paired')}}
    record = {'format': 'spora-ui-transition-v2', 'source_sha256': sha(source),
              'script_sha256': sha(Path(__file__)), 'base_sha256': WEIGHT_SHA,
              'host_sha256': sha(Path(host.__file__)), 'readout_sha256': sha(Path(probe.__file__)),
              'simulated': True, 'transitions': transitions, 'branches': branches, 'summary': summary,
              'comparisons': comparisons}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(record, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(summary))


def catalogs(rows):
    for group, states in host.STATES.items():
        buttons = next(r['buttons'] for r in rows if r['case'].split('-')[0] == group)
        yield group, buttons, states
    yield from (
        ('track', ['跟踪', '停止跟踪'], ('正在跟踪', '跟踪已停止')),
        ('room', ['退出房间', '加入房间'], ('在房间外', '在房间内')),
        ('bookmark', ['添加书签', '移除书签'], ('已有书签', '没有书签')),
        ('alarm', ['关闭提醒', '打开提醒'], ('提醒已关', '提醒已开')),
        ('display', ['横屏', '竖屏'], ('横向显示', '纵向显示')),
        ('privacy', ['公开', '仅自己可见'], ('所有人可见', '私密模式')),
        ('network', ['离线', '上线'], ('离线状态', '在线状态')),
        ('speed', ['恢复原速', '加倍播放'], ('正常速度', '两倍速度')),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
