"""One conversation, two UI roots, one observed success. Frozen natural answers only."""
import argparse
from pathlib import Path
from shutil import copyfile
import time

from scripts import audit_spora_receipt_pairs as prior

flow, runner, study, audit = prior.pairs.flow, prior.runner, prior.study, prior.audit
GRIDS = (
    (('钢琴课', 490, 545), ('吉他课', 970, 920)),
    (('舞蹈课', 675, 625), ('绘画课', 790, 840)),
    (('游泳课', 1010, 945), ('网球课', 470, 525)),
    (('合唱课', 865, 930), ('戏剧课', 710, 660)),
)
QUERIES = {'state': '根据记录，{}的改期申请目前是什么状态？',
           'clock': '根据记录，{}最后一次确认的开始时间是几点？'}


def collect(folder):
    folder.mkdir()
    for g, spec in enumerate(GRIDS):
        base = folder/f'{g}.json'
        items = [flow.Appointment(*a) for a in spec]
        actions = [flow.request(base, item) for item in items]
        for owner, item in enumerate(items):
            path = folder/f'{g}-{owner}.json'
            copyfile(base, path)
            ui = flow.GenerativeUISession.restore(flow.store(path), item.root)
            flow.observe(ui, actions[owner], 'applied', state_code=f'minute-{item.requested}')


def project(folder):
    rows = {f'{task}{owner}': [] for task in QUERIES for owner in range(2)}
    sources = {}
    for g, spec in enumerate(GRIDS):
        items = [flow.Appointment(*a) for a in spec]
        base = folder/f'{g}.json'
        start = flow.capture(base)
        sources[base.name] = audit.sha(base)
        for owner in range(2):
            path = folder/f'{g}-{owner}.json'
            sources[path.name] = audit.sha(path)
            view = flow.snapshot(path, flow.capture(path))
            events = view.state.all_ledger_events()
            states = [flow.read(view, item) for item in items]
            if (start.count != 8 or len(events) != 9 or events[7]['event_hash'] != start.ledger_head_hash
                    or [e['payload']['ui_instance_id'] for e in events if e['kind'] == 'ui.generated']
                    != [a.root for a in items] or states[owner].applied is not True
                    or states[1-owner].applied is not None or events[8]['event_id'] != states[owner].outcome
                    or events[8]['payload']['action_event_id'] != states[owner].action):
                raise ValueError('Unexpected receipt owner or prefix')
            facts = [flow.evidence(s, full=True) for s in states]
            history = ''.join(facts[0][:2]+facts[1][:2]+[facts[owner][2]])
            for task, query in QUERIES.items():
                for target, state in enumerate(states):
                    rows[f'{task}{owner}'].append(dict(
                        question=history+'\n'+query.format(items[target].name), source=path.name,
                        action=state.action, outcome=state.outcome, minute=state.start.minute,
                        status='Y' if state.applied else 'U'))
    return rows, sources


def prepare(tok, folder):
    rows, sources = project(folder)
    batches = {k: list(study.receipt.prompts(tok, group, True)) for k, group in rows.items()}
    for task in QUERIES:
        for owner in range(2):
            key = f'{task}{owner}'
            for i, prompt in enumerate(batches[key]):
                text = tok.apply_chat_template([dict(role='user', content=rows[key][i]['question'])],
                                               tokenize=False, add_generation_prompt=True)
                if '</think>' in text or tok.encode(text, add_special_tokens=False) != prompt:
                    raise ValueError('Not native generation')
                for other in (batches[f'{task}{1-owner}'][i], batches[key][i ^ 1]):
                    if sum(a != b for a, b in zip(prompt, other, strict=True)) != 1:
                        raise ValueError('Expected a single token change')
    if (len({tuple(p) for b in batches.values() for p in b}) != 32
            or study.context.LIMIT != 512 or runner.CAP != 3560*1024**2):
        raise ValueError('Unexpected inputs or budget')
    ui = prior.cross.prior
    modules = (prior, flow, runner, runner.loader, study, study.worlds, study.context, study.receipt,
               study.receipt.readout, audit, ui.research_ui_delivery, ui.research_revision_ledger,
               ui.generative_ui_session)
    files = [Path(__file__), *(Path(m.__file__) for m in modules)]
    files += [runner.ROOT/p for p in ('spora/chat_template_text.py', 'spora/generation_trace.py',
              'spora/research_receipt_view.py', 'spora/research_learned_revision_state.py',
              'spora/research_revision_state.py', 'scripts/audit_spora_ui_reference.py')]
    return dict(rows=rows, sources=sources, inputs=study.sha(batches), model=audit.WEIGHT_SHA,
                synthetic=True, publishable=False, budget=512, batch=8, updates=0,
                code={f.name: audit.sha(f) for f in files},
                review='Complete body only. Separate Y success, U pending, N failure, ambiguity and time. '
                       'Require grounded conclusions on both sides of owner and target swaps. Compare '
                       'ledger, all pending, all applied, first and last. No repeat, tuning or promotion.'), batches


def run(root, generate=None, verify=None, answers=False):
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
    if plan != audit.pinned_json(path, pin) or (saved and saved['protocol'] != protocol):
        raise ValueError('Changed plan or protocol')
    if generate and set(root.iterdir()) != {path, folder}:
        raise FileExistsError('Fresh plan required')
    reference, expected = runner.reference(tok)
    model = runner.load_model() if generate else None
    files, summary = {}, {}
    for name, batch in dict(reference=reference, **batches).items():
        dest = root/(name+'.json')
        data = audit.pinned_json(dest, saved['files'][name]) if saved else runner.decode(model, tok, batch)
        summary[name] = study.verify_batch(tok, batch, data)
        if name == 'reference' and data['sequences'] != expected:
            raise ValueError('Reference mismatch')
        if generate:
            study.save(dest, data)
        files[name] = audit.sha(dest)
        print(name, 'ended', sum(m['ended'] for m in summary[name]), flush=True)
    audit.check_files()
    if audit.sha(path) != pin or prepare(tok, folder)[0] != plan:
        raise ValueError('Source drift')
    if generate:
        peak = prior.torch.cuda.max_memory_allocated()
        if not 0 < peak <= runner.CAP:
            raise ValueError('Over budget')
        study.save(output, dict(protocol=protocol, files=files, summary=summary,
                                seconds=time.perf_counter()-start, peak=peak))
        print('Result', audit.sha(output))
    elif files != saved['files'] or summary != saved['summary'] or not 0 < saved['peak'] <= runner.CAP:
        raise ValueError('Changed generation or budget')
    elif answers:
        for name in batches:
            data = audit.pinned_json(root/(name+'.json'), files[name])
            for i, (seq, meta) in enumerate(zip(data['sequences'], summary[name], strict=True)):
                complete = meta['ended'] and meta['status'] == 'observed' and meta['body']
                text = study.receipt.split_output(tok, seq, True)['answer'] if complete else '---'
                print(name, i, ' '.join(text.split()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--generate')
    mode.add_argument('--verify')
    cli.add_argument('--answers', action='store_true')
    with prior.torch.inference_mode():
        run(**vars(cli.parse_args()))
