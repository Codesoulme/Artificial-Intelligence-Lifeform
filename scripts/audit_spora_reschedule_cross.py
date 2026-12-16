"""Cross registration order, move direction and outcome owner on forked synthetic ledgers."""
import argparse
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
import time

from scripts import audit_spora_reschedule as prior

flow, runner, study, audit, torch = prior.flow, prior.runner, prior.study, prior.audit, prior.torch
OLD = runner.ROOT/'runs/research/spora-reschedule-v1-20261216'
PIN = 'ccfb08c2b34ced5a2cc0b087cfde415050d5a24ba55618955a9f831ce175190d'
MASKS = ('00', '10', '01', '11')
SLOTS = (('书法课', 505, 565), ('摄影课', 955, 880))


def appointments(reverse):
    return tuple(flow.Appointment(name, b, a) if reverse else flow.Appointment(name, a, b)
                 for name, a, b in SLOTS)


def collect(folder):
    folder.mkdir()
    for swap in range(2):
        items = appointments(swap)
        for first in range(2):
            base = folder/f'{swap}{first}-00.json'
            for index in (first, 1-first):
                flow.request(base, items[index])
            for mask in MASKS[1:]:
                path = folder/f'{swap}{first}-{mask}.json'
                copyfile(base, path)
                for i, item in enumerate(items):
                    if mask[i] == '1':
                        ui = flow.GenerativeUISession.restore(flow.store(path), item.root)
                        flow.observe(ui, ui.current.pending_action_event_id, 'applied',
                                     state_code=f'minute-{item.requested}')


def project(folder):
    rows = {key: [] for key in MASKS}
    sources, support = {}, {}
    for swap in range(2):
        items = appointments(swap)
        for first in range(2):
            base = flow.capture(folder/f'{swap}{first}-00.json')
            for mask in MASKS:
                path = folder/f'{swap}{first}-{mask}.json'
                receipt = flow.capture(path)
                view = flow.snapshot(path, receipt)
                events = view.state.all_ledger_events()
                roots = [e['payload']['ui_instance_id'] for e in events if e['kind'] == 'ui.generated']
                if (base.count != 8 or receipt.count != 8+mask.count('1') or events[7]['event_hash'] != base.ledger_head_hash
                        or roots != [items[first].root, items[1-first].root]):
                    raise ValueError('Changed shared prefix or registration order')
                sources[path.name] = dict(receipt=asdict(receipt), sha=audit.sha(path))
                states = [flow.read(view, item) for item in items]
                terminals = [s.outcome for i, s in enumerate(states) if mask[i] == '1']
                if [e['event_id'] for e in events[8:]] != terminals:
                    raise ValueError('Unexpected terminal order')
                facts = [flow.evidence(s, full=True) for s in states]
                lines = facts[first][:2]+facts[1-first][:2]+[f[2] for f in facts if len(f) == 3]
                for i, state in enumerate(states):
                    query = f'\n根据目前的记录，{items[i].name}最后一次确认的开始时间是几点？'
                    key = f'{swap}{i}{mask[i]}'
                    selected = ''.join(flow.evidence(state, full=False))+query
                    if support.setdefault(key, selected) != selected:
                        raise ValueError('Irrelevant event changed support')
                    rows[mask].append(dict(question=''.join(lines)+query, source=path.name, target=i,
                                           action=state.action, outcome=state.outcome, expected=state.start.minute,
                                           support=key))
    rows['support'] = [dict(key=k, question=support[k]) for k in sorted(support)]
    return rows, sources


def prepare(tok, folder):
    result = audit.pinned_json(OLD/'result.json', PIN)
    pin = result['protocol']['plan']
    previous = audit.pinned_json(OLD/'plan.json', pin)
    if (prior.prepare(tok, OLD/'source'/'ui.json', previous['cuts'])[0] != previous
            or result['protocol'] != runner.manifest(pin) or study.context.LIMIT != 512
            or runner.CAP != 3560*1024**2):
        raise ValueError('Changed parent or resource limits')
    rows, sources = project(folder)
    batches = {key: list(study.receipt.prompts(tok, group, True)) for key, group in rows.items()}
    if len({tuple(p) for group in batches.values() for p in group}) != 40:
        raise ValueError('Expected 40 distinct inputs')
    files = dict(previous['sources'], **{Path(__file__).name: audit.sha(Path(__file__))})
    plan = dict(parent=PIN, rows=rows, sources=sources, code=files, inputs=study.sha(batches),
                synthetic=True, publishable=False, model=audit.WEIGHT_SHA, budget=512, batch=8,
                review='Complete visible conclusion only; grade time and unsupported claims separately. '
                       'Strict pairs: both correct and grounded. Separate outcome sensitivity, unrelated '
                       'updates and order. Score each unique support once. No retries or selection.')
    return plan, batches


@torch.inference_mode()
def run(root, generate, verify):
    start = time.perf_counter()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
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
    plan, prompts = prepare(tok, folder)
    if plan != audit.pinned_json(path, pin) or (saved and saved['protocol'] != protocol):
        raise ValueError('Changed plan or protocol')
    reference, old = runner.reference(tok)
    if generate:
        if set(root.iterdir()) != {path, folder}:
            raise FileExistsError('Fresh plan required')
        model = runner.load_model()
    files, summary, visible = {}, {}, []
    for name, batch in dict(reference=reference, **prompts).items():
        dest = root/(name+'.json')
        data = audit.pinned_json(dest, saved['files'][name]) if saved else runner.decode(model, tok, batch)
        summary[name] = study.verify_batch(tok, batch, data)
        if name == 'reference' and data['sequences'] != old:
            raise ValueError('Reference mismatch')
        if generate:
            study.save(dest, data)
        elif name != 'reference':
            for i, (seq, meta) in enumerate(zip(data['sequences'], summary[name], strict=True)):
                complete = meta['ended'] and meta['status'] == 'observed' and meta['body']
                text = study.receipt.split_output(tok, seq, True)['answer'] if complete else '---'
                visible.append((name, i, ' '.join(text.split())))
        files[name] = audit.sha(dest)
        print(name, files[name], 'ended', sum(m['ended'] for m in summary[name]), flush=True)
    audit.check_files()
    if audit.sha(path) != pin or prepare(tok, folder)[0] != plan:
        raise ValueError('Changed sources')
    if saved:
        if files != saved['files'] or summary != saved['summary']:
            raise ValueError('Changed output')
        for item in visible:
            print(*item)
        return
    study.save(output, dict(protocol=protocol, files=files, summary=summary,
                            seconds=time.perf_counter()-start, peak=torch.cuda.max_memory_allocated()))
    print('Result', audit.sha(output))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--generate')
    mode.add_argument('--verify')
    run(**vars(cli.parse_args()))
