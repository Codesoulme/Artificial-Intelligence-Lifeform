"""Compare literal mentions with frozen contextual span selection for UI actions."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

from scripts import audit_spora_ui_compose as ui


TRAIN = (('静音', '全屏'), ('上一页', '刷新'), ('开始播放', '收藏'), ('展开', '置顶'))
EXTRA = (
    ('我只想知道升序和降序的区别。', ''),
    ('不要只看负数的按钮，放一个降序的。', 'B'),
    ('给个只看正数的入口，不用升序。', 'C'),
    ('只看负数和只看正数都别放。', ''),
    ('把只看正数和升序两个键按这个顺序摆出来。', 'CA'),
    ('我想直接点降序和只看负数，顺序照写的来。', 'BD'),
    ('让我点一下升序，别加降序。', 'A'),
    ('别放只看正数，给我只看负数。', 'D'),
)
PARAPHRASES = (
    ('给个从小到大排的按钮。', 'A'),
    ('给个从大到小排的按钮。', 'B'),
    ('我要一个只留下大于零的数的键。', 'C'),
    ('我要一个只留下小于零的数的键。', 'D'),
    ('先放从小到大排，再放只留下大于零的数。', 'AC'),
    ('先放只留下小于零的数，再放从大到小排。', 'DB'),
)
ALIASES = dict(A='从小到大排', B='从大到小排', C='只留下大于零的数', D='只留下小于零的数')
LABELS = {c: v[0] for c, v in ui.CATALOG.items()}


def mentions(question, labels):
    result = []
    for code, label in labels.items():
        start = question.find(label)
        if start >= 0:
            result.append((start, code, label))
    return sorted(result)


def mark(question, start, label):
    return f'请求：{question[:start]}【{label}】{question[start+len(label):]}\n当前是否需要放置标记的按钮？'


def training():
    for a, b in TRAIN:
        for q, chosen in (
            (f'给我一个{a}的按钮。', [a]),
            (f'我想点一下{b}。', [b]),
            (f'解释一下{a}的含义，不要控件。', []),
            (f'{b}是什么意思？', []),
            (f'只想了解{a}与{b}。', []),
            (f'不需要{a}，给个{b}的入口。', [b]),
            (f'需要{a}，别放{b}。', [a]),
            (f'给我两个键，首先{a}，然后{b}。', [a, b]),
            (f'请把{b}和{a}都放出来。', [b, a]),
        ):
            for _, label, _ in mentions(q, {a: a, b: b}):
                yield mark(q, q.index(label), label), 1 if label in chosen else -1
            for clicked in chosen:
                revision = f'原请求：{q} 已完成：{clicked}。只留下尚未完成的操作。'
                for pos, _, label in mentions(revision, {a: a, b: b}):
                    yield mark(revision, pos, label), 1 if label in chosen and label != clicked else -1


def select(question, score=None, *, aliases=False):
    found = mentions(question, LABELS)
    if aliases:
        found = sorted(found + mentions(question, ALIASES))
    trace, choices = [], []
    for pos, code, label in found:
        value = score(mark(question, pos, label)) if score else 1.
        trace.append(dict(start=pos, code=code, label=label, score=value))
        if value > 0 and code not in choices:
            choices.append(code)
    return dict(codes=''.join(choices) if len(choices) <= 2 else None, trace=trace)


def run(output):
    if output.exists():
        raise FileExistsError(output)
    records = ui.demo.restart()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha
    from scripts.deepseek_addressed_read import closed_think_inputs
    from scripts.deepseek_spora_ttt_state_separability_audit import fit_ridge

    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Unexpected backbone')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float16, attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)

    @lru_cache(None)
    @torch.inference_mode()
    def feature(text):
        inputs = closed_think_inputs(tokenizer, text, 'cuda')
        return model.model(**inputs, use_cache=False, output_hidden_states=True).hidden_states[21][0, -1].float().cpu()

    examples = list(training())
    vectors = torch.stack([feature(text) for text, _ in examples])
    labels = torch.tensor([label for _, label in examples])

    @lru_cache(None)
    def score(text):
        return fit_ridge(vectors, labels, feature(text)[None], 0.1).item()

    rows, summary = {}, {}
    for name, dataset in [('explicit', ui.CASES), ('contrast', EXTRA), ('alias', PARAPHRASES)]:
        for mode in ('literal', 'learned', 'given_aliases'):
            if mode == 'given_aliases' and name != 'alias':
                continue
            def decide(question):
                return select(question, score if mode != 'literal' else None, aliases=mode == 'given_aliases')

            key = f'{name}_{mode}'
            rows[key], summary[key] = ui.evaluate(records, decide, dataset)
    result = dict(format='spora-ui-spans-v1', synthetic=True, base_sha256=WEIGHT_SHA,
                  scripts={Path(p).name: sha(Path(p)) for p in (__file__, ui.__file__, ui.demo.__file__)},
                  examples=examples, rows=rows, summary=summary)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(result, file, indent=2, ensure_ascii=False, allow_nan=False)
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    run(parser.parse_args().output)
