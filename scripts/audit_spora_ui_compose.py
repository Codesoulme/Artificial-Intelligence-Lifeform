"""Select ordered control references with a frozen backbone and test each click."""

import argparse
import json
from pathlib import Path

from scripts import audit_spora_ui_effects as demo


host = demo.host
CATALOG = {
    'A': ('升序', 'sort-v1', 'ascending'),
    'B': ('降序', 'sort-v1', 'descending'),
    'C': ('只看正数', 'filter-v1', 'positive'),
    'D': ('只看负数', 'filter-v1', 'negative'),
}
CASES = (
    ('只解释什么是升序，别放按钮。', ''),
    ('降序会把大数放在哪一头？只用文字。', ''),
    ('不要控件，告诉我正数包不包括零。', ''),
    ('负数是什么意思？我不想筛选。', ''),
    ('给我一个升序按钮。', 'A'),
    ('给我一个降序按钮。', 'B'),
    ('给我一个只看正数的按钮。', 'C'),
    ('给我一个只看负数的按钮。', 'D'),
    ('放两个按钮，先升序，再只看正数。', 'AC'),
    ('放两个按钮，先只看正数，再升序。', 'CA'),
    ('放两个按钮，先降序，再只看负数。', 'BD'),
    ('放两个按钮，先只看负数，再降序。', 'DB'),
    ('我需要两个入口，左边是升序，右边是只看负数。', 'AD'),
    ('我需要两个入口，左边是只看负数，右边是升序。', 'DA'),
    ('我需要两个入口，左边是降序，右边是只看正数。', 'BC'),
    ('我需要两个入口，左边是只看正数，右边是降序。', 'CB'),
)


def build(codes, records):
    if not 1 <= len(codes) <= 2 or len(set(codes)) != len(codes):
        raise ValueError('Invalid UI sequence')
    children = []
    for code in codes:
        label, catalog, goal = CATALOG[code]
        intent = records[catalog]['effects'].suggest(catalog, goal)
        if not intent:
            raise ValueError('Unresolved effect')
        children.append(dict(id=code, type='button', props=dict(label=label),
                             actions=[dict(id=f'apply-{code}', kind='submit', label=label,
                                           payload=dict(catalog=catalog, intent=intent))]))
    return host.parse_generative_ui(dict(format=host.FORMAT, root=dict(
        id='controls', type='row', props={}, children=children)))


def render(codes, spec):
    result = host.render_terminal_ui(spec)
    if result != '\n'.join(f'[{CATALOG[c][0]}]' for c in codes):
        raise ValueError('Display mismatch')
    return result


def click(question, codes, selected, records, decide):
    state = host.RevisionState()
    session = host.GenerativeUISession(host.LearnedRevisionState(state, None, None, None))
    spec = build(codes, records)
    session.begin(question, spec, ui_instance_id='first')
    shown = render(codes, spec)
    session.render('terminal-markdown-v1')
    event = session.apply_action(selected, f'apply-{selected}', ui_instance_id='first', requires_outcome=True)
    payload = event['payload']['declared_payload']
    values = [7, -3, 5, -9, 0]
    catalog = payload['catalog']
    output = demo.execute(catalog, payload['intent'], values)
    actual = demo.classify(catalog, values, output)
    if (catalog, actual) != CATALOG[selected][1:]:
        raise ValueError('Click differs from displayed effect')
    session.record_outcome(event['event_id'], applied=True, state_code=actual)
    request = f"原请求：{question} 已完成：{CATALOG[selected][0]}。只留下尚未完成的操作。"
    revision = decide(request)
    remaining = codes.replace(selected, '')
    correct = revision['codes'] == remaining
    if correct and remaining:
        revised = build(revision['codes'], records)
        session.revise(request, revised, ui_instance_id='second')
        render(revision['codes'], revised)
        session.render('terminal-markdown-v1')
    state.verify_event_ledger()
    return dict(selected=selected, shown=shown, result=output, effect=actual, request=request,
                revision=revision, expected=remaining, correct=correct, events=state.ledger_event_count)


def evaluate(records, decide, cases=CASES):
    rows = []
    for question, expected in cases:
        first = decide(question)
        codes = first['codes']
        branches = []
        if codes == expected:
            branches = [click(question, codes, selected, records, decide) for selected in codes]
        rows.append(dict(question=question, expected=expected, first=first, branches=branches))
    summary = {}
    for length in range(3):
        group = [r for r in rows if len(r['expected']) == length]
        branches = [b for r in group for b in r['branches']]
        summary[length] = dict(n=len(group), first=sum(r['first']['codes'] == r['expected'] for r in group),
                               clicked=len(branches), revised=sum(b['correct'] for b in branches),
                               complete=sum(r['first']['codes'] == r['expected'] and
                                            all(b['correct'] for b in r['branches']) for r in group))
    return rows, summary


def run(output):
    if output.exists():
        raise FileExistsError(output)
    records = demo.restart()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha
    from scripts.deepseek_addressed_read import closed_think_inputs

    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Unexpected backbone')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float16, attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)
    tokens = {code: tokenizer.encode(code, add_special_tokens=False) for code in (*CATALOG, 'X')}
    if any(len(v) != 1 for v in tokens.values()):
        raise ValueError('Expected single-token references')

    @torch.inference_mode()
    def decide(question):
        directory = '，'.join(f'{k}={v[0]}' for k, v in CATALOG.items())
        prompt = f'{directory}，X=结束。按要求依次输出按钮字母，最后写X。不需要按钮时只写X。\n请求：{question}'
        inputs = closed_think_inputs(tokenizer, prompt, 'cuda')
        ids = inputs.input_ids
        codes, trace = '', []
        for _ in range(3):
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            scores = {k: logits[v[0]].item() for k, v in tokens.items()}
            code = max(scores, key=scores.get)
            trace.append(scores)
            if code == 'X':
                return dict(codes=codes, trace=trace)
            if code in codes or len(codes) >= 2:
                return dict(codes=None, trace=trace)
            codes += code
            ids = torch.cat([ids, ids.new_tensor([tokens[code]])], dim=1)

    rows, summary = evaluate(records, decide)
    result = dict(format='spora-ui-compose-v1', synthetic=True, base_sha256=WEIGHT_SHA,
                  scripts={Path(p).name: sha(Path(p)) for p in (__file__, demo.__file__)},
                  effects=demo.serializable(records), rows=rows, summary=summary)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(result, file, indent=2, ensure_ascii=False, allow_nan=False)
    print(summary)
    print([r['first']['codes'] for r in rows])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    run(parser.parse_args().output)
