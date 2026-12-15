"""Connect frozen Chinese goal inference with signed local effects."""

import argparse
import json
from pathlib import Path

from scripts import audit_spora_ui_effects as demo
from scripts.audit_spora_ui_semantics import dual, index
from spora import research_ui_effects as memory


TASKS = {
    'sort-v1': (
        ('ascending', '按数值从小到大排列', ('升序排列', '最小的排第一', '把大数放在后面', '别降序，数字往后越来越大')),
        ('descending', '按数值从大到小排列', ('降序排列', '最大的排第一', '把小数放在后面', '别升序，数字往后越来越小')),
    ),
    'filter-v1': (
        ('positive', '只留下大于零的数字', ('筛出正数', '只看零以上的数', '不要零和负数', '我只需要正的那部分')),
        ('negative', '只留下小于零的数字', ('筛出负数', '只看零以下的数', '不要零和正数', '我只需要负的那部分')),
    ),
}


def evaluate(records, margin):
    rows = []
    for catalog, tasks in TASKS.items():
        effects = records[catalog]['effects']
        names = [task[1] for task in tasks]
        for expected, _, questions in tasks:
            for question in questions:
                scores = dual(margin, question, names)
                selected = index(scores['difference'])
                goal = tasks[selected][0] if selected is not None else None
                action = effects.suggest(catalog, goal)
                values = [17, -3, 0, -6, 22, 4]
                observed = demo.execute(catalog, action, values) if action else None
                actual = demo.classify(catalog, values, observed) if observed else None
                rows.append(dict(catalog=catalog, question=question, expected=expected,
                                 scores=scores, goal=goal, action=action, observed=observed,
                                 actual=actual, correct=actual == expected))
    return rows


def run(output):
    if output.exists():
        raise FileExistsError(output)
    records = demo.restart()
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.deepseek_addressed_read import closed_think_inputs

    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Unexpected backbone')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float16, attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)
    (left_token,), (right_token,) = [tokenizer.encode(s, add_special_tokens=False) for s in ('A', 'B')]

    @torch.inference_mode()
    def margin(question, left, right):
        prompt = f'用户说：{question}。希望看到哪种结果？\nA. {left}\nB. {right}\n只答A或B。'
        inputs = closed_think_inputs(tokenizer, prompt, 'cuda')
        scores = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        return (scores[left_token] - scores[right_token]).item()
    rows = evaluate(records, margin)
    summary = {name: sum(r['correct'] for r in rows if r['catalog'] == name) for name in TASKS}
    result = dict(format='spora-ui-goal-effects-v2', synthetic=True, base_sha256=WEIGHT_SHA,
                  source={Path(p).name: sha(Path(p)) for p in (__file__, demo.__file__, memory.__file__)},
                  records=demo.serializable(records), rows=rows, summary=summary)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(summary)
    print([r['question'] for r in rows if not r['correct']])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    run(parser.parse_args().output)
