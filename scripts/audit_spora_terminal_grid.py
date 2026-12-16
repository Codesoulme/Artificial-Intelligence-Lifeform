"""Cross two explicit terminal outcomes on synthetic, replayable UI histories."""
import argparse
from pathlib import Path
from shutil import copyfile
import time

from scripts import audit_spora_receipt_pairs as prior
from scripts import audit_spora_evidence_pairs as pairs

flow, runner, study, audit = prior.pairs.flow, prior.runner, prior.study, prior.audit
CASES = (
    (('陶笛课', 515, 560), ('蜡染课', 905, 850)),
    (('手鼓课', 735, 670), ('版画课', 985, 1055)),
)
MASKS = ('00', '01', '10', '11')


def collect(folder):
    folder.mkdir()
    for case, specs in enumerate(CASES):
        items = [flow.Appointment(*spec) for spec in specs]
        base = folder/f'{case}.json'
        actions = [flow.request(base, item) for item in items]
        for mask in MASKS:
            branch = folder/f'{case}-{mask}.json'
            copyfile(base, branch)
            for i in (case, 1-case):
                item = items[i]
                ui = flow.GenerativeUISession.restore(flow.store(branch), item.root)
                applied = mask[i] == '1'
                minute = item.requested if applied else item.initial
                flow.observe(ui, actions[i], 'applied' if applied else 'rejected', state_code=f'minute-{minute}')


def project(folder):
    rows, sources = [], {}
    for case, specs in enumerate(CASES):
        items = [flow.Appointment(*spec) for spec in specs]
        base = folder/f'{case}.json'
        prefix = flow.capture(base)
        sources[base.name] = audit.sha(base)
        branches = {}
        for mask in MASKS:
            path = folder/f'{case}-{mask}.json'
            view = flow.snapshot(path, flow.capture(path))
            events = view.state.all_ledger_events()
            states = [flow.read(view, item) for item in items]
            order = (case, 1-case)
            if (prefix.count != 8 or len(events) != 10 or events[7]['event_hash'] != prefix.ledger_head_hash
                    or [e['event_id'] for e in events[8:]] != [states[i].outcome for i in order]
                    or any(s.applied is not (bit == '1') for s, bit in zip(states, mask, strict=True))):
                raise ValueError('Unexpected prefix or terminal receipt')
            sources[path.name] = audit.sha(path)
            history = ''.join(''.join(flow.evidence(s, full=True)[:2]) for s in states)
            for i in order:
                status = '成功' if states[i].applied else '拒绝'
                history += f'{items[i].name}改期结果：{status}。'
            branches[mask] = (path.name, states, history)
        for target, item in enumerate(items):
            for bits in MASKS:
                source, states, history = branches[bits if target == 0 else bits[::-1]]
                s = states[target]
                rows.append(dict(source=source, target=target, case=case, bits=bits,
                                 action=s.action, outcome=s.outcome, expected=s.start.minute,
                                 question=history+f'\n根据记录，{item.name}现在几点开始？'))
    return rows, sources


def prepare(tok, folder):
    rows, sources = project(folder)
    prompts = list(study.receipt.prompts(tok, rows, True))
    pairs.check_pairs(prompts)
    for row, ids in zip(rows, prompts, strict=True):
        text = tok.apply_chat_template([dict(role='user', content=row['question'])],
                                       tokenize=False, add_generation_prompt=True)
        if '</think>' in text or tok.encode(text, add_special_tokens=False) != ids:
            raise ValueError('Expected unmodified native chat input')
    if study.context.LIMIT != 512 or runner.CAP != 3560*1024**2:
        raise ValueError('Resource policy drift')
    ui = prior.cross.prior
    modules = (prior, pairs, flow, runner, runner.loader, study, study.worlds, study.context,
               study.receipt, study.receipt.readout, audit, ui.research_ui_delivery,
               ui.research_revision_ledger, ui.generative_ui_session)
    files = [Path(__file__), *(Path(m.__file__) for m in modules)]
    files.extend(runner.ROOT/p for p in ('spora/chat_template_text.py', 'spora/generation_trace.py',
                 'spora/research_learned_revision_state.py', 'spora/research_revision_state.py',
                 'scripts/audit_spora_ui_reference.py'))
    plan = dict(rows=rows, sources=sources, inputs=study.sha(prompts), model=audit.WEIGHT_SHA,
                code={f.name: audit.sha(f) for f in files}, synthetic=True, publishable=False,
                updates=0, budget=512, batch=8, cap=runner.CAP,
                review='Complete native bodies only. Count one distinct valid H:MM or HH:MM in body, '
                       'including fullwidth colon. Multiple, none and incomplete separate. Check paired '
                       'correctness under target and other switches, all four, stale and false updates. '
                       'Compare normalized visible reasoning changes and exact body tokens independently. '
                       'No inference of causation. No resampling, tuning or promotion.')
    return plan, dict(a=prompts[:8], b=prompts[8:])


@prior.torch.inference_mode()
def run(root, generate=None, verify=None):
    started = time.perf_counter()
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
    peak = saved['peak'] if saved else prior.torch.cuda.max_memory_allocated()
    if not 0 < peak <= runner.CAP or audit.sha(path) != pin or prepare(tok, folder)[0] != plan:
        raise ValueError('Source or budget drift')
    if generate:
        study.save(output, dict(protocol=protocol, files=files, summary=summary,
                                seconds=time.perf_counter()-started, peak=peak))
        print('Result', audit.sha(output))
    elif files != saved['files'] or summary != saved['summary']:
        raise ValueError('Changed output')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--generate')
    mode.add_argument('--verify')
    run(**vars(parser.parse_args()))
