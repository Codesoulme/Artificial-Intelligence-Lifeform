"""Check restored selections against an event table and compare two frozen evidence views."""
import argparse
from pathlib import Path
import time

from scripts import audit_spora_ui_pending_intent as base
from spora import research_ui_state_view as views

prior, audit, study, runner = base.prior, base.audit, base.study, base.runner
SCENES = (
    ('展签底色', ('杏白', '松绿', '湖蓝', '浅灰'), True, False),
    ('杯垫形状', ('方形', '圆形', '菱形', '扇形'), False, None),
    ('书脊字体', ('隶书', '楷书', '行书', '宋体'), None, True),
    ('布袋面料', ('亚麻', '帆布', '棉布', '灯芯绒'), None, False),
)
BRANCHES = ('base', 'middle', 'last', 'receipt')
VIEWS = ('history', 'current')
QUESTION = '原申请是否生效？我最后想选哪一项？'


def table(scene, branch):
    _, labels, initial, alternate = SCENES[scene]
    first, middle, other, last = labels
    if branch not in BRANCHES:
        raise ValueError('Unknown intervention')
    desired = first if (scene % 2 == 0) != (branch == 'last') else last
    return dict(submitted=first, middle=other if branch == 'middle' else middle, desired=desired,
                applied=alternate if branch == 'receipt' else initial)


def create(path, scene, source):
    title, labels, *_ = SCENES[scene]
    ui = base.session.GenerativeUISession(prior.pairs.flow.store(path))
    ui.begin(title, base.presentation.ui_spec(labels), ui_instance_id='sample')
    ui.render('terminal')
    action = ui.apply_action('choice-0', 'select-0', ui_instance_id='sample',
                             action_request_id='submit', requires_outcome=True)['event_id']
    base.delivery.observe(ui, action, 'accepted')
    previous = None
    for field in ('middle', 'desired'):
        i = labels.index(source[field])
        previous = base.delivery.record_intent(ui, action, f'choice-{i}', f'select-{i}',
                                               request_id=field, previous=previous)['event_id']
    base.delivery.observe(ui, action, 'timeout')
    if source['applied'] is not None:
        status = 'applied' if source['applied'] else 'rejected'
        base.delivery.observe(ui, action, status, state_code=status)
    return views.selection_views(ui, action)


def check(path, source):
    ui = base.session.GenerativeUISession.restore(prior.pairs.flow.store(path), 'sample')
    state = views.selection_views(ui, ui.current.pending_action_event_id)
    expected = [('submitted', source['submitted']), ('notice', 'accepted'),
                ('selected', source['middle']), ('selected', source['desired']), ('notice', 'timeout')]
    if source['applied'] is not None:
        expected.append(('applied', source['applied']))
    if ([(r['field'], r['value']) for r in state['history']] != expected
            or state['current'] != state['history'][:2]+state['history'][3:]
            or len({r['event'] for r in state['history']}) != len(expected)):
        raise ValueError('Restored evidence differs from event table')
    return state


def project(title, records):
    lines = [title+'操作记录（按发生顺序）：']
    for record in records:
        key, value = record['field'], record['value']
        if key == 'notice':
            lines.append({'accepted': '通知：已受理', 'timeout': '通知：等待超时'}[value])
        elif key == 'applied':
            lines.append('原申请回执：'+('已生效' if value else '未生效'))
        else:
            lines.append({'submitted': '提交：', 'selected': '改选（未另行提交）：'}[key]+value)
    return '\n'.join([*lines, QUESTION])


def collect(folder):
    folder.mkdir()
    for scene in range(len(SCENES)):
        for branch in BRANCHES:
            path = folder/f'{scene}-{branch}.json'
            source = table(scene, branch)
            before = create(path, scene, source)
            if check(path, source) != before:
                raise ValueError('Changed across reload')


def dataset(folder):
    rows = []
    for scene, (title, *_) in enumerate(SCENES):
        for j, branch in enumerate(BRANCHES):
            path = folder/f'{scene}-{branch}.json'
            source = table(scene, branch)
            state = check(path, source)
            for view in (reversed(VIEWS) if j % 2 else VIEWS):
                records = state[view]
                rows.append(dict(scene=scene, branch=branch, view=view, source=audit.sha(path),
                                 head=state['head'], evidence=[r['event'] for r in records], target=source,
                                 question=project(title, records)))
        if rows[-7]['question'] != rows[-6]['question'] or len({r['question'] for r in rows[-8:]}) != 7:
            raise ValueError('Only the superseded choice should collapse')
    return rows


def prepare(tok, folder):
    rows = dataset(folder)
    ids = list(study.receipt.prompts(tok, rows, True))
    if len(set(map(tuple, ids))) != 28 or runner.CAP != 3560*1024**2 or study.context.LIMIT != 512:
        raise ValueError('Sample or budget drift')
    for row, seq in zip(rows, ids, strict=True):
        rendered = tok.apply_chat_template([dict(role='user', content=row['question'])], tokenize=False,
                                           add_generation_prompt=True)
        if '</think>' in rendered or tok.encode(rendered, add_special_tokens=False) != seq:
            raise ValueError('Prompt drift')
    modules = (views, base, base.delivery, base.intent, base.session, base.presentation, prior, prior.pairs.flow,
               audit, study, study.receipt, study.receipt.readout, study.context, study.worlds, runner, runner.loader)
    files = [Path(__file__), *(Path(m.__file__) for m in modules)]
    files.extend(runner.ROOT/'spora'/f for f in ('generative_ui_protocol.py', 'research_learned_revision_state.py',
                 'research_revision_state.py', 'generation_trace.py', 'chat_template_text.py'))
    return dict(rows=rows, inputs=study.sha(ids), code={p.name: audit.sha(p) for p in files},
                model=audit.WEIGHT_SHA, synthetic=True, publishable=False, updates=0, batch=8,
                budget=512, cap=runner.CAP, review=(
                    'Complete final body only. Explicit original applied/not applied/unknown; timeout alone or '
                    'accepted alone insufficient. Require a single latest choice, no invented execution or '
                    'contradiction. Compare both fields and strict passes against base under three interventions. '
                    'Report duplicate-current controls separately, regressions, false success, truncation. '
                    'Advance only with improved strict pairs, no lost strict cases or extra false successes or '
                    'truncations. No repeats, training or publication.')), ids


@prior.torch.inference_mode()
def run(root, generate=None, verify=None):
    start = time.perf_counter()
    tok = prior.setup()
    folder, path, result = root/'source', root/'plan.json', root/'result.json'
    if not generate and not verify:
        root.mkdir(exist_ok=False)
        collect(folder)
        study.save(path, prepare(tok, folder)[0])
        print('Plan', audit.sha(path))
        return
    saved = audit.pinned_json(result, verify) if verify else None
    pin = generate or saved['protocol']['plan']
    protocol = runner.manifest(pin)
    plan, ids = prepare(tok, folder)
    if (plan != audit.pinned_json(path, pin) or (saved and saved['protocol'] != protocol)
            or protocol['allocator'] != 'garbage_collection_threshold:0.91'):
        raise ValueError('Protocol drift')
    if generate and set(root.iterdir()) != {path, folder}:
        raise FileExistsError('Fresh plan required')
    reference, expected = runner.reference(tok)
    model = runner.load_model() if generate else None
    batches = [('reference', reference)]+[(f'scene{i}', ids[8*i:8*i+8]) for i in range(len(SCENES))]
    measured = dict(files={}, summary={})
    answers, controls = [], []
    for name, batch in batches:
        part = {k: {name: saved[k][name]} for k in measured} if saved else None
        values = prior.measure(root, tok, {name: batch}, model, part)
        for key in measured:
            measured[key].update(values[key])
        seqs = audit.pinned_json(root/(name+'.json'), values['files'][name])['sequences']
        if name == 'reference':
            if seqs != expected:
                raise ValueError('Reference mismatch')
            continue
        controls.append(seqs[1] == seqs[2])
        for seq in seqs:
            parsed = study.receipt.split_output(tok, seq, True)
            body = parsed['answer'].strip() if parsed['ended'] and parsed['status'] == 'observed' else ''
            row = plan['rows'][len(answers)]
            tag = study.sha([row, body])[:16]
            answers.append(tag)
            if verify:
                print(tag, row['scene'], row['branch'], row['view'], body or '---')
    audit.check_files()
    peak = saved['peak'] if saved else prior.torch.cuda.max_memory_allocated()
    if (not 0 < peak <= runner.CAP or audit.sha(path) != pin or prepare(tok, folder)[0] != plan
            or len(set(answers)) != len(plan['rows'])):
        raise ValueError('Evidence, answer alignment or budget drift')
    measured.update(tags=answers, controls=controls, protocol=protocol, peak=peak)
    if generate:
        study.save(result, dict(measured, seconds=time.perf_counter()-start))
        print('Result', audit.sha(result))
    elif any(saved[k] != v for k, v in measured.items()):
        raise ValueError('Changed result')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--generate')
    mode.add_argument('--verify')
    run(**vars(cli.parse_args()))
