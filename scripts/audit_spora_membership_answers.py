"""Frozen natural answers about current versus uninterrupted membership."""
import argparse
from pathlib import Path
from shutil import copyfile
import time

from scripts import audit_spora_terminal_grid as grid
from scripts import spora_action_membership as membership

flow, prior, runner, study, audit = grid.flow, grid.prior, grid.runner, grid.study, grid.audit
NAMES = (('藤编课', '拼贴课'), ('泥塑班', '线描班'))


def appointments(case):
    return [flow.Appointment(name, minute, minute+15) for name, minute in zip(NAMES[case], (600, 780))]


def collect(folder):
    folder.mkdir()
    for case in range(2):
        path = folder/f'{case}.json'
        actions = [flow.request(path, item) for item in appointments(case)]
        head = flow.capture(path)
        for action in actions:
            head = membership.move(path, action, None, '甲', expected=head)
        for i, action in enumerate(actions):
            branch = folder/f'{case}-{i}.json'
            copyfile(path, branch)
            away = membership.move(branch, action, '甲', '乙', expected=head)
            membership.move(branch, action, '乙', '甲', expected=away)


def project(folder):
    rows, sources = [], {}
    for case, names in enumerate(NAMES):
        path = folder/f'{case}.json'
        sources[path.name] = audit.sha(path)
        head = flow.capture(path)
        end = f'今天是周五，甲组的课程是{names[0]}和{names[1]}。'
        views = [('只有今天的名单。'+end, None)]
        for i, name in enumerate(names):
            branch = folder/f'{case}-{i}.json'
            sources[branch.name] = audit.sha(branch)
            view = flow.snapshot(branch, flow.capture(branch))
            events = view.state.all_ledger_events()
            actions = [flow.read(view, item).action for item in appointments(case)]
            history = membership.Membership(events)
            if (len(events) != head.count+2 or events[head.count-1]['event_hash'] != head.ledger_head_hash
                    or history.groups != dict.fromkeys(actions, '甲') or history.continuous(head, '甲', actions)
                    or history.changes[-2:] != [(head.count+1, actions[i], '乙'), (head.count+2, actions[i], '甲')]):
                raise ValueError('Unexpected transfer history')
            text = (f'本周完整记录：周一早上{names[0]}和{names[1]}都在甲组。周二{name}转到乙组，'
                    f'周三{name}转回甲组。除此之外没有转组。'+end)
            views.append((text, i))
        for target, name in enumerate(names):
            for text, moved in views:
                for interval, question in enumerate((f'{name}今天在甲组吗？', f'{name}从本周一早上到今天一直都在甲组吗？')):
                    expected = 'Y' if not interval else ('U' if moved is None else 'N' if moved == target else 'Y')
                    rows.append(dict(case=case, target=target, moved=moved, interval=interval,
                                     question=text+'\n根据这些记录，'+question, expected=expected))
    return rows, sources


def prepare(tok, folder):
    rows, sources = project(folder)
    ids = list(study.receipt.prompts(tok, rows, True))
    if len(set(map(tuple, ids))) != 24 or study.context.LIMIT != 512 or runner.CAP != 3560*1024**2:
        raise ValueError('Changed grid or budget')
    for row, seq in zip(rows, ids, strict=True):
        text = tok.apply_chat_template([dict(role='user', content=row['question'])],
                                       tokenize=False, add_generation_prompt=True)
        if '</think>' in text or tok.encode(text, add_special_tokens=False) != seq:
            raise ValueError('Unexpected input')
    ui = prior.cross.prior
    modules = (grid, prior, flow, membership, runner, runner.loader, study, study.worlds, study.context,
               study.receipt, study.receipt.readout, audit, ui.research_ui_delivery,
               ui.research_revision_ledger, ui.generative_ui_session)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules)]
    paths.extend(runner.ROOT/p for p in ('spora/chat_template_text.py', 'spora/generation_trace.py',
                 'spora/research_revision_state.py', 'spora/research_learned_revision_state.py',
                 'spora/research_receipt_view.py', 'scripts/audit_spora_ui_reference.py'))
    plan = dict(rows=rows, sources=sources, inputs=study.sha(ids), model=audit.WEIGHT_SHA,
                code={p.name: audit.sha(p) for p in paths}, synthetic=True, publishable=False,
                updates=0, budget=512, batch=8, cap=runner.CAP,
                review='Only completed observed nonempty bodies. Y yes, N no, U insufficient evidence, '
                       'A unclear or contradictory, - incomplete. Strict requires correct conclusion plus '
                       'accurate explicit basis for the requested time span, no invented facts. Compare both '
                       'sides under mover swap, query swap and removal of history. Report truncation separately. '
                       'Require all four interval mover pairs strict and all four unknowns strict for passage. '
                       'One run only; no tuning, retries or promotion.')
    return plan, {key: ids[i:i+8] for key, i in zip('abc', (0, 8, 16))}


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
    plan, batches = prepare(tok, folder)
    if (plan != audit.pinned_json(path, pin) or (saved and saved['protocol'] != protocol)
            or protocol['allocator'] != 'garbage_collection_threshold:0.91'):
        raise ValueError('Changed plan or protocol')
    if generate and set(root.iterdir()) != {path, folder}:
        raise FileExistsError('Expected a fresh sealed plan')
    reference, expected = runner.reference(tok)
    model = runner.load_model() if generate else None
    result = dict(files={}, summary={})
    for key, batch in dict(reference=reference, **batches).items():
        part = {k: {key: saved[k][key]} for k in result} if saved else None
        values = prior.measure(root, tok, {key: batch}, model, part)
        for k in result:
            result[k].update(values[k])
        if key == 'reference' and audit.pinned_json(root/'reference.json', values['files'][key])['sequences'] != expected:
            raise ValueError('Reference mismatch')
    audit.check_files()
    peak = saved['peak'] if saved else prior.torch.cuda.max_memory_allocated()
    if not 0 < peak <= runner.CAP or audit.sha(path) != pin or prepare(tok, folder)[0] != plan:
        raise ValueError('Source or budget drift')
    if generate:
        study.save(output, dict(result, protocol=protocol, peak=peak, seconds=time.perf_counter()-start))
        print('Result', audit.sha(output))
    elif any(saved[k] != value for k, value in result.items()):
        raise ValueError('Unexpected batch')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--generate')
    mode.add_argument('--verify')
    run(**vars(cli.parse_args()))
