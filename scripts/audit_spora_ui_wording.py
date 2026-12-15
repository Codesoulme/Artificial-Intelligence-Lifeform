"""Matched repetition versus diverse wording on previously unseen binary controls."""

import argparse
import json
from pathlib import Path

from scripts import audit_spora_ui_transition as transition


PHRASES = (
    '现在{}。给我一个能切换当前状态的按钮。',
    '起初是{}。给我改成相反设置的入口。',
    '状态为{}，我想换一下，能提供操作键吗？',
    '{}，让我点一下切换到另一个模式。',
)
HELD_OUT = (
    '目前{}。我需要一个切换键。',
    '这里写着{}。放个控件让我改到另一种状态吧。',
    '系统显示{}，我想反过来，能给个选项吗？',
)
CONTROLS = (
    ('soundtrack', ('取消静音', '静音'), ('声音正常', '没有声音')),
    ('lamp', ('开灯', '关灯'), ('灯是亮的', '灯是灭的')),
    ('camera', ('切到前置', '切到后置'), ('正在使用前置镜头', '正在使用后置镜头')),
    ('background', ('浅色', '深色'), ('日间主题', '夜间主题')),
    ('visibility', ('隐藏面板', '显示面板'), ('面板不可见', '面板可见')),
    ('layout', ('网格', '列表'), ('按格子排', '逐行排列')),
    ('sync', ('停止同步', '启动同步'), ('同步已停', '同步中')),
    ('orientation', ('向左对齐', '向右对齐'), ('靠左', '靠右')),
)


def trials(controls, phrases, split):
    for name, buttons, states in controls:
        for wording, phrase in enumerate(phrases):
            for i, status in enumerate(states):
                yield {'split': split, 'case': name, 'wording': wording, 'question': phrase.format(status),
                       'buttons': list(buttons), 'expected': buttons[1-i]}


def metrics(rows, decisions):
    groups = {}
    for row, prediction in zip(rows, decisions, strict=True):
        groups.setdefault(row['case'], []).append(row['expected'] == prediction['choice'])
    return {'correct': sum(map(sum, groups.values())), 'n': len(rows),
            'controls_all_correct': sum(map(all, groups.values())),
            'action_correct': sum(p['action'] == r['expected'] for r, p in zip(rows, decisions, strict=True)),
            'text': sum(p['choice'] == '文字' for p in decisions)}


def run(output):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha
    probe = transition.host.experiment.probe
    if output.exists():
        raise FileExistsError(output)
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Backbone mismatch')
    train = list(probe.requests('train', probe.TRAIN))
    controls = [(str(i), buttons, states) for i, (buttons, states) in enumerate(transition.TRAIN_STATES)]
    diverse = list(trials(controls, PHRASES, 'train'))
    test = list(trials(CONTROLS, HELD_OUT, 'test'))
    regression = [r for r in probe.dataset() if r['split'] != 'train']
    rows = train + diverse + test + regression
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float16, attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)
    vectors = probe.capture(model, tokenizer, rows)[:, :, probe.LAYERS.index(21)]
    first = list(range(len(train)))
    literal = [len(train) + i for i, r in enumerate(diverse) if not r['wording']]
    start = len(train) + len(diverse)
    conditions = {'original': first + literal, 'repeat': first + literal * len(PHRASES),
                  'diverse': list(range(start))}
    results, summary = {}, {}
    for name, training in conditions.items():
        indices = training + list(range(start, len(rows)))
        group = [rows[i] for i in indices]
        scores = probe.predict(vectors[indices], group)[len(training):]
        opposite = [dict(r, buttons=r['buttons'][::-1]) if r['split'] != 'train' else r for r in group]
        swapped = vectors[indices].clone()
        swapped[len(training):] = swapped[len(training):, [0, 2, 1]]
        reversed_scores = probe.predict(swapped, opposite)[len(training):]
        if any(p['choice'] != q['choice'] for p, q in zip(scores, reversed_scores, strict=True)):
            raise ValueError('Order-dependent results')
        results[name] = {'training': training, 'scores': scores}
        summary[name] = {'test': metrics(test, scores[:len(test)]),
                         'regression': probe.summarize(regression, scores[len(test):])}
    result = {'format': 'spora-ui-wording-v1', 'script_sha256': sha(Path(__file__)),
              'readout_sha256': sha(Path(probe.__file__)), 'base_sha256': WEIGHT_SHA,
              'rows': rows, 'eval_start': start, 'reversed_match': True, 'results': results,
              'summary': summary}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    run(parser.parse_args().output)
