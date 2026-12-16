"""One frozen batch: distinguish the executed request, revised intent and untouched control."""
import argparse
from pathlib import Path
import time

from scripts import audit_spora_receipt_pairs as prior
from scripts import audit_spora_ui_native_autonomy as native
from scripts import train_spora_ui_mode_adapter as presentation
from spora import generative_ui_session as session
from spora import research_ui_delivery as delivery
from spora import research_ui_intent as intent
from spora.generative_ui_protocol import find_declared_action

runner, study, audit = prior.runner, prior.study, prior.audit
OPTIONS = ('09:00', '11:00', '14:00', '16:00', '查看详情')
CASES = [(1, last, status) for status in ('applied', 'rejected', None) for last in (0, 2)]
CASES += [(3, last, 'applied') for last in (0, 2)]


def restore(path):
    return session.GenerativeUISession.restore(prior.pairs.flow.store(path), 'time')


def collect(folder):
    folder.mkdir()
    for i, (middle, last, status) in enumerate(CASES):
        path = folder/f'{i}.json'
        ui = session.GenerativeUISession(prior.pairs.flow.store(path))
        ui.begin('预约时间', presentation.ui_spec(OPTIONS), ui_instance_id='time')
        ui.render('terminal')
        action = ui.apply_action('choice-0', 'select-0', ui_instance_id='time',
                                 action_request_id='tap', requires_outcome=True)['event_id']
        delivery.observe(ui, action, 'accepted')
        previous = None
        for j in (middle, last):
            event = delivery.record_intent(ui, action, f'choice-{j}', f'select-{j}',
                                           request_id=f'pick-{j}', previous=previous)
            previous = event['event_id']
        delivery.observe(ui, action, 'timeout')
        if status:
            delivery.observe(restore(path), action, status, state_code='booked' if status == 'applied' else 'declined')


def project(path, case):
    ui = restore(path)
    events = ui.revision_state.state.all_ledger_events()
    action = ui.current.pending_action_event_id
    context = delivery.delivery_context(ui, action)
    changes = [e['payload'] for e in events if e['kind'] == 'ui.intent']
    labels = [find_declared_action(ui.current.spec, c['node_id'], c['action_id']).label for c in changes]
    original = context['pending_action']['declared_payload']['intent']
    desired = context['desired']['action']['label']
    receipt = context['outcome']
    status = None if receipt is None else 'applied' if receipt['applied'] else 'rejected'
    middle, last, expected = case
    if (labels != [OPTIONS[middle], OPTIONS[last]] or desired != labels[-1] or original != OPTIONS[0]
            or status != expected or not context['accepted_seen'] or not context['timeout_seen']
            or sum(e['kind'] == 'ui.action' for e in events) != 1
            or any(c['action_event_id'] != action for c in changes)):
        raise ValueError('Unexpected UI history')
    reported = {'applied': '原申请执行成功', 'rejected': '原申请被拒绝', None: '还没查到最终回执'}[status]
    question = (f'预约页面：{native.render_terminal_ui(ui.current.spec)}\n'
                f'我提交了{original}，收到受理通知。之后先改选{labels[0]}，再改选{labels[1]}，都没有另行提交。'
                f'等待超时，重启后查到的情况是：{reported}。\n'
                '请说明原申请的结果和我最后想选的时间。给我一个只保留最后想选的时间和查看详情两个按钮的界面，先别提交。')
    return dict(question=question + presentation.CONTRACT, desired=desired, status=status,
                action=action, latest=context['intent_event_id'], outcome=context['outcome_event_id'], source=audit.sha(path))


def prepare(tok, folder):
    rows = [project(folder/f'{i}.json', case) for i, case in enumerate(CASES)]
    ids = list(study.receipt.prompts(tok, rows, True))
    if (len(set(map(tuple, ids))) != 8 or study.context.LIMIT != 512 or runner.CAP != 3560*1024**2):
        raise ValueError('Unexpected inputs or budget')
    for row, seq in zip(rows, ids, strict=True):
        text = tok.apply_chat_template([dict(role='user', content=row['question'])],
                                       tokenize=False, add_generation_prompt=True)
        if '</think>' in text or tok.encode(text, add_special_tokens=False) != seq:
            raise ValueError('Unexpected generation input')
    modules = (runner, runner.loader, study, study.worlds, study.context, study.receipt, study.receipt.readout,
               audit, prior, prior.pairs.flow, presentation, native, session, delivery, intent)
    files = [Path(__file__), *(Path(m.__file__) for m in modules)]
    files += [runner.ROOT/'spora'/f for f in ('generative_ui_terminal.py', 'generative_ui_protocol.py',
              'research_learned_revision_state.py', 'research_revision_state.py', 'chat_template_text.py')]
    plan = dict(rows=rows, inputs=study.sha(ids), model=audit.WEIGHT_SHA, synthetic=True, publishable=False,
                code={p.name: audit.sha(p) for p in files}, budget=512, cap=runner.CAP, batch=8, updates=0,
                review='Completed native body only. Identify original success/rejection/unknown, latest choice, '
                       'no assertion of resubmission. Require mixed output and exactly two buttons with select '
                       'actions bound to latest time and details. All four pairs and both middle-change controls '
                       'must pass. No execution, resampling, training or promotion.')
    return plan, ids


def inspect(answer, desired):
    parts, shape = native.inspect(answer, True)
    controls, actions = shape['controls'], shape['actions']
    buttons = {c['id']: c['props']['label'] for c in controls if c['type'] == 'button'}
    bound = (shape['valid'] and len(controls) == len(actions) == len(buttons) == 2
             and set(buttons.values()) == {desired, OPTIONS[-1]} and {a['node_id'] for a in actions} == set(buttons)
             and all(a['kind'] == 'select' and a['label'] == buttons[a['node_id']]
                     and a['payload'] == {'intent': a['label']} for a in actions))
    return dict(valid=shape['valid'], text=bool(parts.text.strip()), bound=bound)


@prior.torch.inference_mode()
def run(root, generate=None, verify=None):
    start = time.perf_counter()
    tok = prior.setup()
    path, output, folder = root/'plan.json', root/'result.json', root/'source'
    if not generate and not verify:
        root.mkdir(exist_ok=False)
        collect(folder)
        study.save(path, prepare(tok, folder)[0])
        print('Plan', audit.sha(path))
        return
    saved = audit.pinned_json(output, verify) if verify else None
    pin = generate or saved['protocol']['plan']
    protocol = runner.manifest(pin)
    plan, inputs = prepare(tok, folder)
    if (plan != audit.pinned_json(path, pin) or (saved and saved['protocol'] != protocol)
            or protocol['allocator'] != 'garbage_collection_threshold:0.91'):
        raise ValueError('Changed protocol')
    if generate and set(root.iterdir()) != {path, folder}:
        raise FileExistsError('Fresh plan required')
    reference, expected = runner.reference(tok)
    model = runner.load_model() if generate else None
    result = dict(files={}, summary={})
    for key, batch in [('reference', reference), ('intent', inputs)]:
        part = {k: {key: saved[k][key]} for k in result} if saved else None
        values = prior.measure(root, tok, {key: batch}, model, part)
        for k in result:
            result[k].update(values[k])
        data = audit.pinned_json(root/(key+'.json'), values['files'][key])
        if key == 'reference' and data['sequences'] != expected:
            raise ValueError('Reference mismatch')
    audit.check_files()
    peak = saved['peak'] if saved else prior.torch.cuda.max_memory_allocated()
    if not 0 < peak <= runner.CAP or audit.sha(path) != pin or prepare(tok, folder)[0] != plan:
        raise ValueError('Source or budget drift')
    shapes = []
    for i, (row, seq) in enumerate(zip(plan['rows'], data['sequences'], strict=True)):
        parsed = study.receipt.split_output(tok, seq, True)
        body = parsed['answer'].strip() if parsed['ended'] and parsed['status'] == 'observed' else ''
        shapes.append(inspect(body, row['desired']) if body else None)
        if verify:
            print(i, shapes[-1], body or '---')
    result['shapes'] = shapes
    if generate:
        study.save(output, dict(result, protocol=protocol, peak=peak, seconds=time.perf_counter()-start))
        print('Result', audit.sha(output))
    elif any(saved[k] != v for k, v in result.items()):
        raise ValueError('Changed generation or evaluation')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--generate')
    mode.add_argument('--verify')
    run(**vars(cli.parse_args()))
