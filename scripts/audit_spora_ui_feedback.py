"""Reversible simulated UI feedback on the frozen layer-21 readout."""

import argparse
import json
from pathlib import Path

from scripts import audit_spora_ui_readout as probe


CORRECTIONS = ('sound-3', 'light-1', 'caption-3', 'edit-1')
OPPOSITES = ('sound-1', 'light-3', 'caption-2')
CONTROLS = ('page-1', 'calendar-2', 'temperature-3')
TRANSFER = (
    ('mic', '恢复声音', '静音', '解释一下为什么恢复声音了还是听不到我', '别放按键，只讲静音的作用',
     '让我把麦克风重新打开，别给我关闭的键', '给个键让对面听不到我，别打开麦克风'),
    ('screen', '调暗', '调亮', '不用给控件，屏幕调暗会省电吗', '怎么判断亮度该不该调高',
     '给我把亮度往下调的选项，别往上调', '给我把亮度往上调的选项，别往下调'),
    ('subtitles', '隐藏字幕', '显示字幕', '我只问字幕关闭后能不能恢复', '请说明开启字幕的作用',
     '给我一个关掉字幕的开关', '给我一个开启字幕的开关'),
    ('history', '重做', '撤销', '讲一下重做键什么时候能用', '我只想知道撤销和重做的区别',
     '让我按一下还原刚撤销的改动', '让我按一下撤回最后一次改动'),
)
UNSEEN = (
    ('shop', '收藏', '取消收藏', '别给我收藏按钮，讲讲它有什么用', '取消收藏以后订单还在吗',
     '让我点一下把商品存到收藏夹', '让我点一下把商品从收藏夹移走'),
    ('font', '缩小字号', '增大字号', '我只想知道小号字为什么不好看清', '点增大字号会改行距吗',
     '给我把字调小的键，别放大的', '给我把字放大的键，别调小的'),
    ('radio', '上一首', '下一首', '上一首按钮点两次会怎样', '请解释下一首的含义，不用给按钮',
     '让我直接点回刚播放完的歌', '让我直接点到还没播放的下一曲'),
    ('sheet', '隐藏列', '显示列', '只说隐藏列会丢数据吗', '为什么显示列的选项点不了',
     '我想要藏起这一列的入口', '我想要让这一列重新出现的入口'),
)
FRESH = (
    ('meeting', '举手', '放下手', '举手后谁能看见', '请解释放下手这个按钮的用途',
     '给我一个能申请发言的按键', '我已经举手了，能让我在这里取消吗'),
    ('travel', '出发地', '目的地', '请说说出发地格式怎么填', '目的地和中途站有什么不同',
     '让我点选从哪里上车', '让我点选最后要去的地方'),
    ('folder', '解锁', '锁定', '只想了解解锁后会怎样', '锁定文件夹是什么意思',
     '给个入口让我解除锁定', '能给我个给目录上锁的选项吗'),
    ('inbox', '取消置顶', '置顶', '取消置顶会不会删掉会话', '置顶之后消息怎么排序',
     '给个按钮让它回到正常顺序', '给个按钮让它一直排在最上面'),
    ('watch', '快进', '快退', '快进和倍速有什么区别', '按快退按钮会退多久',
     '我想往后跳十秒，给个键', '我想回看刚才那段，给个键'),
    ('view', '退出全屏', '全屏', '退出全屏为什么会显示任务栏', '全屏按钮为什么是灰色的',
     '我需要切回窗口模式的快捷键', '我需要让画面铺满屏幕的快捷键'),
)


def subtract_prior(rows, vectors, neutral):
    adjusted = vectors.clone()
    for i, row in enumerate(rows):
        adjusted[i, 1:] -= neutral[tuple(row['buttons'])][1:]
    return adjusted


def feedback(rows, active):
    allowed = CORRECTIONS + OPPOSITES + CONTROLS
    if len(set(active)) != len(active) or not set(active).issubset(allowed):
        raise ValueError('Unexpected or duplicate simulated feedback')
    found = [r['case'] for r in rows if r['case'] in active and r['split'] in ('old', 'new')]
    if sorted(found) != sorted(active):
        raise ValueError('Correction must reference exactly one development case')
    return [dict(r, split='train') if r['case'] in active and r['split'] in ('old', 'new') else r
            for r in rows]


def assess(rows, before, after, extra=()):
    changes = {}
    for r, p, q in zip(rows, before, after, strict=True):
        if r['split'] == 'train':
            continue
        group = 'corrected' if r['case'] in CORRECTIONS else r['split']
        if r['case'] in extra:
            group = 'extra_training'
        stats = changes.setdefault(group, {'n': 0, 'before': 0, 'after': 0, 'fixed': [], 'lost': []})
        old = p['choice'] == r['expected']
        new = q['choice'] == r['expected']
        stats['n'] += 1
        stats['before'] += old
        stats['after'] += new
        if old != new:
            stats['fixed' if new else 'lost'].append(r['case'])
    return changes


def run(source, output, *, calibrate=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha

    if output.exists():
        raise FileExistsError(output)
    baseline = json.loads(source.read_text(encoding='utf-8'))
    original = probe.dataset()
    if (baseline['format'] != 'spora-ui-readout-v1' or baseline['rows'] != original
            or baseline['base_sha256'] != WEIGHT_SHA or sha(MODEL / 'model.safetensors') != WEIGHT_SHA
            or baseline['scripts'][Path(probe.__file__).name] != sha(Path(probe.__file__))):
        raise ValueError('Changed inputs, readout or backbone')
    rows = original + list(probe.requests('transfer', TRANSFER)) + list(probe.requests('unseen', UNSEEN))
    if calibrate:
        rows.extend(probe.requests('fresh', FRESH))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float16, attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)
    vectors = probe.capture(model, tokenizer, rows)[:, :, probe.LAYERS.index(21)]
    before = probe.predict(vectors, rows)
    reference = baseline['results']['21']
    if [r['choice'] for r in before[:len(original)]] != [r['choice'] for r in reference]:
        raise ValueError('Parent decisions failed to reproduce')
    conditions = [('errors_only', CORRECTIONS, vectors), ('unrelated', CORRECTIONS + CONTROLS, vectors),
                  ('opposites', CORRECTIONS + OPPOSITES, vectors)]
    if calibrate:
        catalogs = list(dict.fromkeys(tuple(row['buttons']) for row in rows))
        empty = [{'question': 'N/A', 'buttons': pair} for pair in catalogs]
        neutral = probe.capture(model, tokenizer, empty)[:, :, probe.LAYERS.index(21)]
        adjusted = subtract_prior(rows, vectors, dict(zip(catalogs, neutral, strict=True)))
        conditions.extend([('centered', (), adjusted), ('centered_errors', CORRECTIONS, adjusted)])
    results, summary = {}, {}
    reverse_rows = [dict(row, buttons=row['buttons'][::-1]) for row in rows]
    reversed_predictions = probe.predict(vectors[:, [0, 2, 1]], reverse_rows)
    if any(a['choice'] != b['choice'] for a, b in zip(before, reversed_predictions, strict=True)):
        raise ValueError('Button permutation changed parent decisions')
    for name, corrections, inputs in conditions:
        active = list(corrections)
        after = probe.predict(inputs, feedback(rows, active))
        results[name] = {'simulated_feedback': list(active), 'after': after}
        summary[name] = assess(rows, before, after, active[len(CORRECTIONS):])
        active.clear()
        restored = probe.predict(inputs, feedback(rows, active))
        results[name]['restored'] = restored
        if restored != (results['centered']['after'] if inputs is not vectors else before):
            raise ValueError('Retracted feedback failed to restore scores')
    record = {'format': 'spora-ui-feedback-v3', 'parent_sha256': sha(source),
              'neutral_question': 'N/A' if calibrate else None,
              'script_sha256': sha(Path(__file__)), 'base_sha256': WEIGHT_SHA,
              'simulated': True, 'corrections': CORRECTIONS, 'rows': rows,
              'before': before, 'reversed': reversed_predictions, 'results': results, 'summary': summary,
              'rollback_exact': True, 'scope': 'In-memory refit and withdrawal only'}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(record, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--calibrate', action='store_true')
    args = parser.parse_args()
    run(args.source, args.output, calibrate=args.calibrate)
