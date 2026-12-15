"""Simulated state changes with one model-selected catalog reference per turn."""

import argparse
import json
from pathlib import Path

from scripts import audit_spora_ui_feedback as experiment
from spora.generative_ui_protocol import FORMAT, parse_generative_ui
from spora.generative_ui_session import GenerativeUISession
from spora.generative_ui_terminal import render_terminal_ui
from spora.research_learned_revision_state import LearnedRevisionState
from spora.research_revision_state import RevisionState


# State after each respective action, in the same order as the catalog.
STATES = {
    'meeting': ('已举手', '手已放下'),
    'folder': ('已解锁', '已锁定'),
    'inbox': ('未置顶', '已置顶'),
    'view': ('窗口模式', '全屏模式'),
}


def reference(buttons, selected):
    if len(buttons) != 2 or len(set(buttons)) != 2 or selected not in buttons:
        raise ValueError('Unknown or ambiguous catalog reference')
    code = f'option-{buttons.index(selected)}'
    return parse_generative_ui({
        'format': FORMAT,
        'root': {'id': 'control', 'type': 'button', 'props': {'label': selected},
                 'actions': [{'id': 'change', 'kind': 'submit', 'label': selected,
                              'payload': {'intent': code}}]},
    })


def branch(row, selected, accepted, decide, *, override=False):
    group = row['case'].split('-')[0]
    buttons = row['buttons']
    result = {'case': row['case'], 'accepted': accepted, 'override': override,
              'initial': selected, 'success': False}
    if selected != row['expected']:
        return {**result, 'blocked': 'initial'}
    state = RevisionState()
    session = GenerativeUISession(LearnedRevisionState(state, None, None, None))
    spec = reference(buttons, selected)
    session.begin(row['question'], spec, ui_instance_id='first')
    result['rendered'] = render_terminal_ui(spec)
    session.render('terminal-markdown-v1')
    event = session.apply_action('control', 'change', ui_instance_id='first', action_request_id='sim')
    code = event['payload']['declared_payload']['intent']
    index = ['option-0', 'option-1'].index(code)
    if buttons[index] != selected or result['rendered'] != f'[{selected}]':
        raise ValueError('Render or event does not match the selection')
    actual = index if accepted else 1 - index
    if override:
        actual = 1 - actual
    expected = buttons[1 - actual]
    status = STATES[group][actual]
    outcome = '生效' if accepted else '未生效'
    question = f'上次按了{buttons[index]}，操作{outcome}。现在{status}。给我一个能切换当前状态的按钮。'
    prediction = decide(question, buttons)
    result.update(status=status, expected=expected, question=question, prediction=prediction)
    if prediction['choice'] == expected:
        next_spec = reference(buttons, prediction['choice'])
        revision = session.revise(question, next_spec, ui_instance_id='second')
        if revision['payload']['parent_action_event_id'] != event['event_id']:
            raise ValueError('Unbound revision')
        result['final'] = render_terminal_ui(next_spec)
        session.render('terminal-markdown-v1')
        result['success'] = (result['final'] == f'[{expected}]'
                             and next_spec.root.actions[0].payload['intent'] == f'option-{1 - actual}')
    else:
        result['blocked'] = 'revision'
    state.verify_event_ledger()
    result['events'] = state.ledger_events
    return result


def run(source, output):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha

    if output.exists():
        raise FileExistsError(output)
    probe = experiment.probe
    baseline = json.loads(source.read_text(encoding='utf-8'))
    if (baseline['format'] != 'spora-ui-feedback-v3' or baseline['base_sha256'] != WEIGHT_SHA
            or baseline['script_sha256'] != sha(Path(experiment.__file__))
            or sha(MODEL / 'model.safetensors') != WEIGHT_SHA):
        raise ValueError('Wrong experiment or backbone')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float16, attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)
    train = list(probe.requests('train', probe.TRAIN))
    rows = list(probe.requests('fresh', experiment.FRESH))
    layer = probe.LAYERS.index(21)
    vectors = probe.capture(model, tokenizer, train + rows)[:, :, layer]
    first = probe.predict(vectors, train + rows)[len(train):]
    previous = {r['case']: p['choice'] for r, p in zip(baseline['rows'], baseline['before'], strict=True)}
    if any(previous[r['case']] != p['choice'] for r, p in zip(rows, first, strict=True)):
        raise ValueError('First-turn choices did not reproduce')

    def decide(question, buttons):
        item = {'question': question, 'buttons': buttons, 'split': 'revision'}
        features = probe.capture(model, tokenizer, [item])[:, :, layer]
        return probe.predict(torch.cat([vectors[:len(train)], features]), train + [item])[-1]

    branches = [branch(row, p['choice'], accepted, decide)
                for row, p in zip(rows, first, strict=True)
                if row['case'].split('-')[0] in STATES and row['expected'] != probe.TEXT
                for accepted in (False, True)]
    summary = {key: sum(b['success'] for b in branches if b['accepted'] == flag)
               for key, flag in [('switch', True), ('retain', False)]}
    summary.update(branches=len(branches), entered=sum('events' in b for b in branches),
                   correct_initial=sum(r['expected'] == p['choice'] for r, p in zip(rows, first, strict=True)))
    record = {'format': 'spora-ui-reference-v1', 'source_sha256': sha(source),
              'script_sha256': sha(Path(__file__)), 'base_sha256': WEIGHT_SHA,
              'synthetic': True, 'layout': 'host single button', 'rows': rows, 'first': first,
              'branches': branches, 'summary': summary}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(record, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
