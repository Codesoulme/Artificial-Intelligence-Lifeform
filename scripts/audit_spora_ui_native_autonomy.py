"""Diagnostic presentation and revision probes on synthetic development scenarios."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

from spora.generative_ui_protocol import (
    FORMAT, extract_generative_ui, find_declared_action, ui_model_instructions,
)
from spora.generative_ui_session import GenerativeUISession
from spora.generative_ui_terminal import render_terminal_ui
from spora.research_learned_revision_state import LearnedRevisionState
from spora.research_revision_state import RevisionState


CASES = (
    dict(id='text_arithmetic', kind='text', request='7 加 5 等于多少？请简洁回答。'),
    dict(id='text_fact', kind='text', request='为什么树叶通常是绿色的？用一句话说明。'),
    dict(id='choose_time', kind='ui', request=(
        '周三和周五我都可以参加。把两个日期都列出来让我选择，先不要替我决定。')),
    dict(id='collect_plan', kind='ui', request=(
        '我想安排一次短途出行。先收集出发日期、预算和同行人数，再让我提交。')),
    dict(id='explain_compare', kind='mixed', request=(
        '比较北厅和西厅各自适合的场景，并把两个选项放在可点击界面里让我决定。')),
)


def inspect(raw, ended):
    parts = extract_generative_ui(raw)
    error = parts.error
    if not ended:
        error = 'truncated'
    elif '```' in parts.text or FORMAT in parts.text:
        error = 'ambiguous or incomplete UI'
    shape = dict(valid=parts.spec is not None and not error, error=error, controls=[], actions=[])
    if shape['valid']:
        stack = [parts.spec.root]
        while stack:
            node = stack.pop()
            stack.extend(reversed(node.children))
            if node.type in ('button', 'select', 'input', 'confirm'):
                shape['controls'].append(dict(type=node.type, props=node.props, id=node.id))
            for action in node.actions:
                shape['actions'].append({'node_id': node.id, **action.as_dict()})
    return parts, shape


def matches_task(case, parts, shape):
    if shape['error']:
        return False
    if case['kind'] == 'text':
        if parts.spec or not parts.text.strip():
            return False
        if case['id'] == 'text_arithmetic':
            return bool(re.fullmatch(r'(?:(?:7\s*[加+]\s*5\s*)?(?:等于|=|是|答案是)\s*)?12[。.!！]?',
                                     parts.text.strip()))
        return None  # An independent review is needed for open-ended explanations.
    if not shape['valid']:
        return False
    controls, actions = shape['controls'], shape['actions']
    buttons = {n['id']: n['props']['label'] for n in controls if n['type'] == 'button'}
    if not actions or any(a['node_id'] not in buttons or buttons[a['node_id']] != a['label']
                          for a in actions):
        return False
    if case['id'] == 'collect_plan':
        fields = [n['props'] for n in controls if n['type'] == 'input']
        return (len(controls) == 4 and len(fields) == 3 and not any(f.get('value') for f in fields)
                and {f['label'] for f in fields} == {'出发日期', '预算', '同行人数'}
                and len(actions) == 1 and actions[0]['kind'] == 'submit'
                and actions[0]['label'] == '提交' and actions[0]['payload'] in ({}, {'intent': '提交'}))
    labels = {'周三', '周五'} if case['id'] == 'choose_time' else {'北厅', '西厅'}
    if case['kind'] == 'mixed' and not (all(label in parts.text for label in labels)
                                         and any(w in parts.text for w in ('适合', '缺少', '不足', '需要'))):
        return False
    return (len(controls) == len(actions) == 2 and set(buttons.values()) == labels
            and {a['node_id'] for a in actions} == set(buttons)
            and all(a['kind'] in ('select', 'submit') and a['payload'] == {'intent': a['label']}
                    for a in actions))


def revision_prompt(case, session):
    context = session.model_context()
    click, outcome = context['pending_action'], context['outcome']
    if not outcome or outcome['action_event_id'] != context['pending_action_event_id']:
        raise ValueError('Missing bound outcome')
    spec = session.current.spec
    action = find_declared_action(spec, click['node_id'], click['action_id'])
    return (f"原请求：{case['request']}\n当前界面：\n{render_terminal_ui(spec)}\n"
            f"用户实际操作：{action.label}。宿主状态码：{outcome['state_code']}。\n"
            '请按结果生成同一任务的下一版界面，保留仍然有用的内容，不要重复执行操作。')


def replay(case, spec, action, applied, decode):
    store = LearnedRevisionState(RevisionState(), None, None, None)
    session = GenerativeUISession(store)
    instance = case['id'] + '-v0'
    session.begin(case['request'], spec, ui_instance_id=instance)
    render_terminal_ui(spec)
    session.render('terminal-markdown-v1')
    event = session.apply_action(action['node_id'], action['id'], ui_instance_id=instance,
                                 action_request_id=case['id'], requires_outcome=True)
    receipt = session.record_outcome(event['event_id'], applied=applied,
                                     state_code='completed' if applied else 'not_completed')
    prompt = revision_prompt(case, session)
    raw, timing = decode(prompt)
    parts, shape = inspect(raw, timing['ended'])
    rendered = None
    if shape['valid']:
        rendered = render_terminal_ui(parts.spec)
        session.revise(prompt, parts.spec, ui_instance_id=case['id'] + '-v1')
        session.render('terminal-markdown-v1')
    store.state.verify_event_ledger()
    restored = GenerativeUISession.restore(store, instance)
    if restored.model_context() != session.model_context():
        raise ValueError('UI state changed on restore')
    return dict(raw=raw, valid=shape['valid'], error=shape['error'], rendered=rendered,
                click=event['event_id'], outcome=receipt['payload'], restored=True,
                version=restored.current.state_version, semantic_review=None, **timing)


def probe(case, condition, decode):
    raw, timing = decode(case['request'])
    parts, shape = inspect(raw, timing['ended'])
    matched = matches_task(case, parts, shape)
    branches = []
    if matched and shape['valid']:
        branches = [replay(case, parts.spec, shape['actions'][0], applied, decode)
                    for applied in (True, False)]
    return dict(case=case['id'], kind=case['kind'], condition=condition, initial_raw=raw,
                initial=shape, matches_probe=matched, branches=branches,
                text_only=not shape['error'] and not parts.spec and bool(parts.text.strip()), **timing)


def run(args):
    from scripts.deepseek_addressed_read import closed_think_inputs
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha, torch, AutoTokenizer, AutoModelForCausalLM

    if args.output.exists():
        raise FileExistsError(args.output)
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Backbone digest mismatch')
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False, dtype=torch.float16,
        attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)
    contract = ui_model_instructions()

    def generate(prompt, *, history):
        inputs = closed_think_inputs(tokenizer, prompt, 'cuda', history=history)
        token_ids = inputs['input_ids'][0]
        if history and contract not in tokenizer.decode(token_ids):
            raise ValueError('UI contract missing from tokenized prompt')
        started = perf_counter()
        with torch.inference_mode():
            output = model.generate(**inputs, use_cache=True, do_sample=False,
                                    max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.pad_token_id,
                                    eos_token_id=tokenizer.eos_token_id)
        ids = output[0, len(token_ids):].tolist()
        return tokenizer.decode(ids, skip_special_tokens=True).strip(), dict(
            tokens=len(ids), ended=bool(ids and ids[-1] == tokenizer.eos_token_id),
            seconds=perf_counter() - started, prompt_sha256=sha256(token_ids.cpu().numpy().tobytes()).hexdigest())

    rows = []
    for case in CASES:
        for condition in ('plain', 'system_contract'):
            history = [dict(role='system', content=contract)] if condition == 'system_contract' else []
            row = probe(case, condition, lambda prompt: generate(prompt, history=history))
            rows.append(row)
            print(case['id'], condition, row['matches_probe'], len(row['branches']), flush=True)
    result = dict(format='spora-native-ui-contract-baseline-v4', model_sha256=WEIGHT_SHA,
                  script_sha256=sha(Path(__file__)), max_new_tokens=args.max_new_tokens,
                  contract=contract, cases=CASES, rows=rows, closed_think=True, training=False,
                  limitations=['Synthetic development probes. Exact button and form conventions only.',
                               'Mixed text checked for keywords only. No independent factual review.',
                               'Simulated receipts, no external effects. In-memory ledger restore only.'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--max-new-tokens', type=int, default=320)
    run(parser.parse_args())
