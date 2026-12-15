"""Train isolated layout and ordered catalog pointers on frozen DeepSeek features."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from scripts import audit_spora_ui_compose as ui
from scripts.audit_spora_ui_shortform import TRANSFER
from spora import research_ui_pointers as heads
from spora.research_source_receipt import canonical_payload


BASE = (
    ('播放', '停止', '全屏', '静音'),
    ('复制', '粘贴', '撤销', '重做'),
    ('放大', '缩小', '展开', '折叠'),
    ('保存', '预览', '打印', '刷新'),
)
SQL = tuple(v[0] for v in ui.CATALOG.values())
OLD = ('旋转', '置顶', '裁剪', '加锁')
NEW = ('调亮', '调暗', '左移', '右移')


def dataset():
    rows = []

    def add(split, labels, question, layout='text', order=()):
        rows.append(dict(split=split, labels=list(labels), question=question,
                         layout=layout, selected=[labels[i] for i in order]))

    for labels in BASE:
        for i in range(4):
            j = (i + 1) % 4
            for layout, prompt in (
                ('row', '横排放两个按钮，先{}，后{}。'),
                ('col', '竖排放两个按钮，先{}，后{}。'),
                ('row', '我要并排的两个键，左边{}，右边{}。'),
                ('col', '把{}和{}两个控件上下排列。'),
            ):
                add('train', labels, prompt.format(labels[i], labels[j]), layout, (i, j))
            add('train', labels, f'{labels[i]}和{labels[j]}分别是什么意思？')
            add('train', labels, f'我点了{labels[i]}三次，又点两次，总共几次？')
    for i, j in ((0, 2), (2, 0), (1, 3), (3, 1)):
        for layout, prompt in (
            ('row', '两个按钮左右放置，{}在左，{}在右。'),
            ('col', '给我两行按钮，第一行{}，下一行{}。'),
        ):
            add('feedback', SQL, prompt.format(SQL[i], SQL[j]), layout, (i, j))
    for kind, q, expected, layout in TRANSFER:
        add('old_' + kind, OLD, q, layout or 'text', [OLD.index(x) for x, _ in expected])
    for split, labels, paraphrases in (
        ('sql', SQL, ('小数值排前面', '大数值排前面', '只留下大于零的数', '只留下小于零的数')),
        ('new', NEW, ('增加亮度', '降低亮度', '向左挪', '向右挪')),
    ):
        for i, j in ((0, 3), (3, 0), (1, 2), (2, 1)):
            for layout, prompt in (
                ('row', '左右各放一个按钮，左边{}，右边{}。'),
                ('col', '上下各放一个按钮，上面{}，下面{}。'),
            ):
                for kind, names in (('explicit', labels), ('natural', paraphrases)):
                    add(split + '_' + kind, labels, prompt.format(names[i], names[j]), layout, (i, j))
        add(split + '_text', labels, f'只要解释{labels[0]}和{labels[1]}的区别。')
        add(split + '_text', labels, f'按了{labels[2]}四次和{labels[3]}七次，总共按了几次？')
    if len(set(r['question'] for r in rows)) != len(rows):
        raise ValueError('Repeated question')
    return rows


def prompts(row):
    prefix = '请求：' + row['question']
    yield prefix + '\n需要文字、横排控件还是竖排控件？'
    for label in row['labels']:
        yield prefix + f'\n候选按钮：{label}。这个按钮应排第几？'


def capture(rows):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.deepseek_addressed_read import closed_think_inputs
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha

    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Unexpected backbone')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float16, attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)
    texts = [text for row in rows for text in prompts(row)]
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), 8):
            ids = [closed_think_inputs(tokenizer, t, 'cpu')['input_ids'][0]
                   for t in texts[start:start+8]]
            lengths = torch.tensor([len(x) for x in ids], device='cuda')
            inputs = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=0).cuda()
            mask = torch.arange(inputs.shape[1], device='cuda')[None] < lengths[:, None]
            states = model.model(input_ids=inputs, attention_mask=mask.long(), use_cache=False,
                                 output_hidden_states=True).hidden_states[21]
            vectors.append(states[torch.arange(len(ids)), lengths-1].float().cpu())
            if start % 160 == 0:
                print(start, '/', len(texts), flush=True)
    return torch.cat(vectors).view(len(rows), 5, -1), WEIGHT_SHA


def fingerprint(value):
    return sha256(canonical_payload(value)).hexdigest()


def load(folder):
    from scripts.deepseek_local_baseline import WEIGHT_SHA
    rows = dataset()
    saved = torch.load(folder / 'capture.pt', map_location='cpu', weights_only=True)
    if (saved['base'] != WEIGHT_SHA or saved['cases'] != fingerprint(rows)
            or saved['prompts'] != fingerprint([list(prompts(r)) for r in rows])
            or saved['features'].shape[:2] != (len(rows), 5)
            or not torch.isfinite(saved['features']).all()):
        raise ValueError('Stale pointer features')
    return rows, saved['features']


def match(row, choice):
    return row['layout'] == choice['layout'] and row['selected'] == choice['selected']


def score(rows, features, head):
    predictions = []
    summary = {}
    for row, x in zip(rows, features, strict=True):
        p = heads.predict(head, x, row['labels'])
        for n in range(1, 4):
            order = [0] + [1 + (k + n) % 4 for k in range(4)]
            labels = [row['labels'][j-1] for j in order[1:]]
            other = heads.predict(head, x[order], labels)
            if any(other[k] != p[k] for k in ('layout', 'selected', 'slots')):
                raise ValueError('Unstable catalog order')
        predictions.append(p)
        group = summary.setdefault(row['split'], dict(n=0, layout=0, slots=0, exact=0))
        group['n'] += 1
        group['layout'] += row['layout'] == p['layout']
        group['slots'] += row['selected'] == p['slots']
        group['exact'] += match(row, p)
    return predictions, summary


def train(rows, features, corrections):
    allowed = set(corrections)
    if any(type(i) is not int or not 0 <= i < len(rows) or rows[i]['split'] != 'feedback'
           for i in allowed):
        raise ValueError('Unexpected feedback source')
    indices = [i for i, r in enumerate(rows) if r['split'] == 'train' or i in allowed]
    return heads.fit([rows[i] for i in indices], features[indices])


def run(folder, output):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    rows, features = load(folder)
    parent = train(rows, features, [])
    before, baseline = score(rows, features, parent)
    print('baseline', baseline, flush=True)
    corrections = [i for i, r in enumerate(rows) if r['split'] == 'feedback' and not match(r, before[i])]
    candidate = train(rows, features, corrections)
    after, updated = score(rows, features, candidate)
    print('updated', updated, flush=True)
    output.mkdir(parents=True, exist_ok=False)
    for name, params in [('parent', parent), ('candidate', candidate)]:
        torch.save(params, output / (name + '.pt'))
    report = dict(format='spora-ui-pointer-pilot-v1', synthetic=True, cases=rows,
                  capture=sha256((folder / 'capture.pt').read_bytes()).hexdigest(),
                  corrections=corrections, parent=before, candidate=after, baseline=baseline, updated=updated)
    with (output / 'pilot.json').open('x', encoding='utf-8') as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)


def main(folder):
    folder.mkdir(parents=True, exist_ok=False)
    rows = dataset()
    features, base = capture(rows)
    torch.save(dict(features=features, base=base, cases=fingerprint(rows),
                    prompts=fingerprint([list(prompts(r)) for r in rows])), folder / 'capture.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--pilot', type=Path)
    args = parser.parse_args()
    if args.pilot:
        run(args.folder, args.pilot)
    else:
        main(args.folder)
