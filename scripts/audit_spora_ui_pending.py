"""Compare candidate controls with actual outcome receipts in isolation."""

import argparse
import json
from pathlib import Path

from scripts import audit_spora_ui_spans as spans


ui = spans.ui
host = ui.host


def question(label, selected, applied):
    status = '已生效' if applied else '未生效'
    return f'当前按钮：{label}。用户按了{selected}，操作{status}。这个按钮还需要保留吗？'


def examples():
    for pair in spans.TRAIN:
        for clicked in pair:
            for label in pair:
                for applied in (False, True):
                    yield question(label, clicked, applied), -1 if applied and label == clicked else 1


def branch(records, codes, selected, applied, score):
    state = host.RevisionState()
    session = host.GenerativeUISession(host.LearnedRevisionState(state, None, None, None))
    spec = ui.build(codes, records)
    session.begin('只保留未完成的操作', spec, ui_instance_id='first')
    ui.render(codes, spec)
    session.render('terminal-markdown-v1')
    event = session.apply_action(selected, f'apply-{selected}', ui_instance_id='first', requires_outcome=True)
    payload = event['payload']['declared_payload']
    actual = 'unchanged'
    if applied:
        data = [-3, 1, 6, 0, -2]
        catalog = payload['catalog']
        result = ui.demo.execute(catalog, payload['intent'], data)
        actual = ui.demo.classify(catalog, data, result)
        if (catalog, actual) != ui.CATALOG[selected][1:]:
            raise ValueError('Receipt does not match the control')
    session.record_outcome(event['event_id'], applied=applied, state_code=actual)
    context = session.model_context()
    nodes = context['spec']['root']['children']
    clicked = context['pending_action']['node_id']
    label = next(n['props']['label'] for n in nodes if n['id'] == clicked)
    scores = {n['id']: score(question(n['props']['label'], label, context['outcome']['applied']))
              for n in nodes}
    choice = ''.join(k for k, v in scores.items() if v > 0)
    expected = codes.replace(selected, '') if applied else codes
    correct = choice == expected and all(scores.values())
    if correct:
        revised = ui.build(choice, records)
        session.revise('只保留未完成的操作', revised, ui_instance_id='second')
        ui.render(choice, revised)
        session.render('terminal-markdown-v1')
    state.verify_event_ledger()
    return dict(codes=codes, selected=selected, applied=applied, scores=scores, expected=expected,
                choice=choice, correct=correct, events=state.ledger_event_count)


def run(output):
    if output.exists():
        raise FileExistsError(output)
    records = ui.demo.restart()
    import torch
    from functools import lru_cache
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

    @torch.inference_mode()
    def feature(text):
        inputs = closed_think_inputs(tokenizer, text, 'cuda')
        return model.model(**inputs, use_cache=False, output_hidden_states=True).hidden_states[21][0, -1].float().cpu()

    train = list(examples())
    vectors = torch.stack([feature(text) for text, _ in train])
    labels = torch.tensor([label for _, label in train])

    @lru_cache(None)
    def score(text):
        return fit_ridge(vectors, labels, feature(text)[None], 0.1).item()

    rows = [branch(records, codes, selected, applied, score)
            for _, codes in ui.CASES if len(codes) == 2
            for selected in codes for applied in (False, True)]
    summary = dict(success=sum(r['correct'] for r in rows if r['applied']),
                   failed=sum(r['correct'] for r in rows if not r['applied']),
                   all_four=sum(all(r['correct'] for r in rows if r['codes'] == c)
                                for c in {r['codes'] for r in rows}))
    result = dict(format='spora-ui-pending-v1', synthetic=True, base_sha256=WEIGHT_SHA,
                  scripts={Path(p).name: sha(Path(p)) for p in (__file__, ui.__file__, spans.__file__)},
                  train=train, rows=rows, summary=summary)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(result, file, indent=2, ensure_ascii=False, allow_nan=False)
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    run(parser.parse_args().output)
