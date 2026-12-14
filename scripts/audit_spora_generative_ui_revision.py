"""Replay frozen button proposals against paired synthetic flow outcomes."""

import argparse
import json
from pathlib import Path

from scripts import audit_spora_generative_ui_constrained as audit
from spora.generative_ui_session import GenerativeUISession
from spora.generative_ui_terminal import render_terminal_ui
from spora.research_learned_revision_state import LearnedRevisionState
from spora.research_revision_state import RevisionState


def replay(case, first, *, accepted, decode):
    catalog = case['catalog']
    result = {'case': case['case'], 'accepted': accepted, 'revised': False}
    score = audit.inspect(first['raw'], case['expected'], case['expected_intent'])
    if not (score['joint_match'] and first['ended_with_eos']):
        return {**result, 'blocked_at': 'initial'}

    # Each counterfactual branch uses a fresh memory-only ledger.
    state = RevisionState()
    session = GenerativeUISession(LearnedRevisionState(state, None, None, None))
    spec = audit.parse_generative_ui(json.loads(first['raw']))
    session.begin(case['prompt'], spec, ui_instance_id='flow-0')
    result['initial_render'] = render_terminal_ui(spec)
    session.render('terminal-markdown-v1')
    event = session.apply_action(spec.root.id, spec.root.actions[0].id,
                                 ui_instance_id='flow-0', action_request_id='simulation')
    action = event['payload']['declared_payload']
    running = (action['intent'] == 'continue') == accepted
    expected = '暂停' if running else '继续'
    feedback = {'action': action, 'accepted': accepted, 'running': running}
    contract = case['prompt'][case['prompt'].index('[SPORA_UI_CONTRACT]'):]
    text = (
        f"上一版界面：{result['initial_render']}\n"
        f"操作结果：{json.dumps(feedback, ensure_ascii=False)}\n"
        '请按当前状态生成下一版按钮。运行中只能暂停，已暂停只能继续。'
        'running 为 true 表示运行中，为 false 表示已暂停。\n' + contract
    )
    raw, tokens, seconds, ended = decode(text, catalog)
    score = audit.inspect(raw, expected, catalog[expected])
    result.update(prompt=text, feedback=feedback, expected=expected, ended_with_eos=ended,
                  generated_tokens=tokens, seconds=seconds, **score)
    if score['joint_match'] and ended:
        next_spec = audit.parse_generative_ui(json.loads(raw))
        revision = session.revise(text, next_spec, ui_instance_id='flow-1')
        if revision['payload']['parent_action_event_id'] != event['event_id']:
            raise ValueError('Revision is not bound to the simulated action')
        result['final_render'] = render_terminal_ui(next_spec)
        session.render('terminal-markdown-v1')
        result['revised'] = True
    else:
        result['blocked_at'] = 'revision'
    state.verify_event_ledger()
    result['events'] = state.ledger_events
    return result


def run(source, output):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from lmformatenforcer import JsonSchemaParser
    from lmformatenforcer.integrations.transformers import (
        build_token_enforcer_tokenizer_data, build_transformers_prefix_allowed_tokens_fn,
    )
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha

    if output.exists():
        raise FileExistsError(output)
    baseline = json.loads(source.read_text(encoding='utf-8'))
    if (baseline['format'] != 'spora-generative-ui-constrained-audit-v3'
            or baseline['base_sha256'] != WEIGHT_SHA
            or baseline['script_sha256'] != sha(Path(audit.__file__))
            or sha(MODEL / 'model.safetensors') != WEIGHT_SHA):
        raise ValueError('Incompatible baseline, decoder or backbone')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float16, attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)
    tokenizer_data = build_token_enforcer_tokenizer_data(tokenizer)

    def decode(text, catalog):
        allowed = build_transformers_prefix_allowed_tokens_fn(
            tokenizer_data, JsonSchemaParser(audit.schema_for(catalog, catalog.values())))
        return audit.generate(model, tokenizer, text, allowed=allowed, limit=baseline['max_new_tokens'])

    rows = []
    for case in audit.cases():
        if case['group'] != 'continue':
            continue
        first, = (r for r in baseline['rows'] if r['case'] == case['case']
                  and r['condition'] == 'schema_constrained')
        if any(first[k] != v for k, v in case.items()):
            raise ValueError('Changed case or prompt')
        for accepted in (False, True):
            row = replay(case, first, accepted=accepted, decode=decode)
            rows.append(row)
            print(row['case'], accepted, row['revised'], flush=True)
    result = {'format': 'spora-ui-synthetic-flow-v1', 'source_sha256': sha(source),
              'script_sha256': sha(Path(__file__)), 'base_sha256': WEIGHT_SHA,
              'synthetic_actions': True, 'rows': rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
        file.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
