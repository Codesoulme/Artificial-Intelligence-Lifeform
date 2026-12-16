"""Compare text and mixed answers on identical restored, synthetic user histories."""
import argparse
from pathlib import Path
import time

from scripts import audit_spora_ui_pending_intent as base

audit, study, runner = base.audit, base.study, base.runner
SCENES = (('名片工艺', ('烫银', '压纹', '覆膜'), 0, 1, 2),
          ('画框材质', ('竹材', '金属', '原木'), 2, 0, 1))
RECEIPTS = {'applied': '原申请已执行成功', 'rejected': '原申请已被拒绝', None: '原申请仍未查到最终结果'}
MODES = {'text': '只用文字回答，不要附界面。',
         'mixed': '文字回答后附上界面，只放我最后想选的选项和查看详情两个按钮。'}
CASES = [(scene, changed, status) for status in RECEIPTS for scene in range(2) for changed in (False, True)]


def history(path, case, create=False):
    scene, changed, status = case
    name, options, first, middle, other = SCENES[scene]
    last = other if changed else first
    spec = base.presentation.ui_spec((*options, base.OPTIONS[-1]))
    if create:
        ui = base.session.GenerativeUISession(base.prior.pairs.flow.store(path))
        ui.begin(name, spec, ui_instance_id='order')
        ui.render('terminal')
        action = ui.apply_action(f'choice-{first}', f'select-{first}', ui_instance_id='order',
                                 action_request_id='submit', requires_outcome=True)['event_id']
        base.delivery.observe(ui, action, 'accepted')
        previous = None
        for j, index in enumerate((middle, last)):
            previous = base.delivery.record_intent(ui, action, f'choice-{index}', f'select-{index}',
                                                   request_id=str(j), previous=previous)['event_id']
        base.delivery.observe(ui, action, 'timeout')
        if status:
            base.delivery.observe(ui, action, status, state_code=status)
    ui = base.session.GenerativeUISession.restore(base.prior.pairs.flow.store(path), 'order')
    action = ui.current.pending_action_event_id
    ctx = base.delivery.delivery_context(ui, action)
    events = ui.revision_state.state.all_ledger_events()
    choices = [e['payload'] for e in events if e['kind'] == 'ui.intent']
    labels = [base.find_declared_action(ui.current.spec, c['node_id'], c['action_id']).label for c in choices]
    original = ctx['pending_action']['declared_payload']['intent']
    desired = ctx['desired']['action']['label']
    result = ctx['outcome']
    observed = None if result is None else ('applied' if result['applied'] else 'rejected')
    if (ctx['spec'] != spec.as_dict() or original != options[first] or desired != options[last]
            or labels != [options[middle], desired] or any(c['action_event_id'] != action for c in choices)
            or observed != status or not ctx['accepted_seen'] or not ctx['timeout_seen']
            or sum(e['kind'] == 'ui.action' for e in events) != 1):
        raise ValueError('Unexpected paired history')
    prompt = (f'{name}页面：{base.native.render_terminal_ui(ui.current.spec)}\n'
              f'我提交了{original}，收到受理通知。后来先改选{labels[0]}，最后改选{labels[1]}，都没重新提交。'
              f'等待超时后重启查询：{RECEIPTS[observed]}。\n'
              '请说明原申请的结果和我最后想选的选项。不要再次提交。')
    return dict(history=prompt, source=audit.sha(path), status=observed, desired=desired,
                original=original, intermediate=labels[0], head=ctx['ledger_head'])


def pairs(folder):
    rows = []
    for i, case in enumerate(CASES):
        row = history(folder/f'{i}.json', case)
        # Keep both arms together; alternate their positions within each batch.
        for mode in (reversed(MODES) if i % 2 else MODES):
            rows.append(dict(row, pair=i, mode=mode, question=row['history']+MODES[mode]+base.presentation.CONTRACT))
    return rows


def prepare(tok, folder):
    rows = pairs(folder)
    ids = list(study.receipt.prompts(tok, rows, True))
    if len(set(map(tuple, ids))) != 24 or study.context.LIMIT != 512 or runner.CAP != 3560*1024**2:
        raise ValueError('Unexpected sample or budget')
    for row, seq in zip(rows, ids, strict=True):
        prompt = tok.apply_chat_template([dict(role='user', content=row['question'])],
                                         tokenize=False, add_generation_prompt=True)
        if '</think>' in prompt or tok.encode(prompt, add_special_tokens=False) != seq:
            raise ValueError('Unexpected prompt')
    modules = (base, base.prior, base.prior.pairs.flow, base.native, base.presentation, base.session,
               base.delivery, base.intent, runner, runner.loader, study, study.worlds, study.context,
               study.receipt, study.receipt.readout, audit)
    files = [Path(__file__), *(Path(m.__file__) for m in modules)]
    files.extend(runner.ROOT/'spora'/f for f in ('generative_ui_terminal.py', 'generative_ui_protocol.py',
                 'research_learned_revision_state.py', 'research_revision_state.py', 'chat_template_text.py'))
    return dict(rows=rows, inputs=study.sha(ids), code={p.name: audit.sha(p) for p in files},
                model=audit.WEIGHT_SHA, synthetic=True, publishable=False, updates=0, batch=8,
                budget=512, cap=runner.CAP, review=(
                    'Review only completed final answers. Explicit original outcome (timeout alone is not an '
                    'unknown outcome), explicit latest label, no invented resubmission. Allow unambiguous named '
                    'fields for facts, not an option list. Text needs prose without UI or code. Mixed needs '
                    'prose plus a valid block with exactly the requested two buttons, verified in isolation. '
                    'Count joint facts, false execution, completion, strict mode and paired transitions separately. '
                    'No revision of pending orders, format repair, training, resampling or promotion.')), ids


def inspect(body, row):
    parts, shape = base.native.inspect(body, True)
    score = base.inspect(body, row['desired'])
    score['plain_candidate'] = bool(score['text'] and parts.spec is None and not shape['error']
                                    and not body.lstrip().startswith(('{', '[', '<')))
    score['replayed'] = False
    if row['mode'] == 'mixed' and score['bound'] and score['text'] and row['status'] is not None:
        # Use independent in-memory sessions for the two mutually exclusive clicks.
        for action in shape['actions']:
            ui = base.session.GenerativeUISession(base.prior.pairs.flow.store(None))
            ui.begin(row['question'], parts.spec, ui_instance_id='preview')
            base.native.render_terminal_ui(parts.spec)
            ui.render('terminal')
            ui.apply_action(action['node_id'], action['id'], ui_instance_id='preview', action_request_id='test')
            restored = base.session.GenerativeUISession.restore(ui.revision_state, 'preview')
            click = restored.model_context()['pending_action']
            if (click['declared_payload'] != {'intent': action['label']}
                    or restored.model_context() != ui.model_context()):
                raise ValueError('Unexpected simulated action')
        score['replayed'] = True
    return score


@base.prior.torch.inference_mode()
def run(root, generate=None, verify=None):
    start = time.perf_counter()
    tok = base.prior.setup()
    folder, path, output = root/'source', root/'plan.json', root/'result.json'
    if not generate and not verify:
        root.mkdir(exist_ok=False)
        folder.mkdir()
        for i, case in enumerate(CASES):
            history(folder/f'{i}.json', case, True)
        study.save(path, prepare(tok, folder)[0])
        print('Plan', audit.sha(path))
        return
    saved = audit.pinned_json(output, verify) if verify else None
    pin = generate or saved['protocol']['plan']
    protocol = runner.manifest(pin)
    plan, ids = prepare(tok, folder)
    if (plan != audit.pinned_json(path, pin) or (saved and saved['protocol'] != protocol)
            or protocol['allocator'] != 'garbage_collection_threshold:0.91'):
        raise ValueError('Protocol drift')
    if generate and set(root.iterdir()) != {path, folder}:
        raise FileExistsError('Fresh plan required')
    reference, expected = runner.reference(tok)
    batches = {'reference': reference, **{f'pair{i}': ids[i:i+8] for i in range(0, len(ids), 8)}}
    model = runner.load_model() if generate else None
    answers = []
    result = dict(files={}, summary={})
    for name, batch in batches.items():
        part = {k: {name: saved[k][name]} for k in result} if saved else None
        values = base.prior.measure(root, tok, {name: batch}, model, part)
        for k in result:
            result[k].update(values[k])
        seqs = audit.pinned_json(root/(name+'.json'), values['files'][name])['sequences']
        if name == 'reference':
            if seqs != expected:
                raise ValueError('Reference mismatch')
            continue
        for seq in seqs:
            parsed = study.receipt.split_output(tok, seq, True)
            body = parsed['answer'].strip() if parsed['ended'] and parsed['status'] == 'observed' else ''
            row = plan['rows'][len(answers)]
            answers.append(dict(body=study.sha(body), shape=inspect(body, row) if body else None))
            if verify:
                print(row['pair'], row['mode'], row['status'], row['desired'], body or '---')
    audit.check_files()
    peak = saved['peak'] if saved else base.prior.torch.cuda.max_memory_allocated()
    if (not 0 < peak <= runner.CAP or audit.sha(path) != pin or prepare(tok, folder)[0] != plan
            or len(answers) != len(plan['rows'])):
        raise ValueError('Source or budget drift')
    result.update(answers=answers, protocol=protocol, peak=peak)
    if generate:
        study.save(output, dict(result, seconds=time.perf_counter()-start))
        print('Result', audit.sha(output))
    elif any(saved[k] != v for k, v in result.items()):
        raise ValueError('Changed evaluation')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--generate')
    mode.add_argument('--verify')
    run(**vars(cli.parse_args()))
