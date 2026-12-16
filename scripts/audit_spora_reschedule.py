"""Compare a visibility prefix against the supporting records of its last confirmed time."""
import argparse
from dataclasses import asdict
from pathlib import Path
import time

from scripts import spora_reschedule as flow
from scripts import run_spora_receipt_streamed as runner
from spora import research_ui_delivery, research_revision_ledger, generative_ui_session
from spora.research_ui_delivery import observe

study, audit, torch = runner.study, runner.audit, runner.torch
A = flow.Appointment('陶艺课', 575, 650)
B = flow.Appointment('声乐课', 850, 925)
# Order: A before/after its receipt; B before/after its own receipt.
CHECKS = ((1, A, 575), (2, A, 650), (0, B, 850), (1, B, 925))


def collect(path):
    a, b = flow.request(path, A), flow.request(path, B)
    cuts = [flow.capture(path)]
    for item, key in ((B, b), (A, a)):
        ui = flow.GenerativeUISession.restore(flow.store(path), item.root)
        observe(ui, key, 'applied', state_code=f'minute-{item.requested}')
        cuts.append(flow.capture(path))
    return [asdict(c) for c in cuts]


def questions(path, cuts):
    if [c['count'] for c in cuts] != [8, 9, 10] or flow.capture(path) != flow.ReadReceipt(**cuts[-1]):
        raise ValueError('Unexpected reschedule history')
    rows = []
    for index, (cut, target, expected) in enumerate(CHECKS):
        view = flow.snapshot(path, flow.ReadReceipt(**cuts[cut]))
        schedules = {p: flow.read(view, p) for p in (A, B)}
        if (schedules[A].applied, schedules[B].applied) != ((None, None), (None, True), (True, True))[cut]:
            raise ValueError('Incorrect observation boundary')
        current = schedules[target]
        if current.start.minute != expected:
            raise ValueError('Projection disagrees with independent target')
        # The two initial applications precede B's receipt, which precedes A's.
        history = [line for p in (A, B) for line in flow.evidence(schedules[p], full=True)[:2]]
        history.extend(flow.evidence(schedules[p], full=True)[-1] for p in (B, A)
                       if schedules[p].outcome is not None)
        query = f'根据目前的记录，{target.name}最后一次确认的开始时间是几点？'
        pair = []
        for arm, lines in [('history', history), ('support', flow.evidence(current, full=False))]:
            pair.append(dict(case=index, cut=cut, arm=arm, question=''.join(lines)+'\n'+query,
                             expected=expected, action=current.action, outcome=current.outcome))
        rows.extend(pair[::-1] if index in (1, 2) else pair)
    return rows


def prepare(tok, path, cuts):
    rows = questions(path, cuts)
    prompts = list(study.receipt.prompts(tok, rows, True))
    if len({tuple(p) for p in prompts}) != 8 or study.context.LIMIT != 512:
        raise ValueError('Repeated input or changed budget')
    modules = (flow, runner, runner.loader, study, study.worlds, study.context, study.receipt,
               study.receipt.readout, audit, research_ui_delivery, research_revision_ledger, generative_ui_session)
    files = [Path(__file__), *(Path(m.__file__) for m in modules)]
    files += [runner.ROOT/p for p in ('spora/chat_template_text.py', 'spora/generation_trace.py',
              'spora/research_receipt_view.py', 'spora/research_learned_revision_state.py',
              'spora/research_revision_state.py', 'scripts/audit_spora_ui_reference.py')]
    plan = dict(synthetic=True, publishable=False, rows=rows, cuts=cuts, ledger=audit.sha(path),
                inputs=study.sha(prompts), budget=512, model=audit.WEIGHT_SHA,
                sources={f.name: audit.sha(f) for f in files},
                review='Complete visible answers only. Correct time; separately check contradictions and '
                       'invented claims. Both times per course must pass. No format instruction or retry.')
    return plan, prompts


@torch.inference_mode()
def run(root, generate, verify):
    start = time.perf_counter()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    path, output, state = root/'plan.json', root/'result.json', root/'source'/'ui.json'
    if not generate and not verify:
        root.mkdir(exist_ok=False)
        state.parent.mkdir()
        plan, _ = prepare(tok, state, collect(state))
        study.save(path, plan)
        print('Plan', audit.sha(path))
        return
    saved = audit.pinned_json(output, verify) if verify else None
    pin = generate or saved['protocol']['plan']
    protocol = runner.manifest(pin)
    plan = audit.pinned_json(path, pin)
    expected, prompts = prepare(tok, state, plan['cuts'])
    if expected != plan or (saved and saved['protocol'] != protocol):
        raise ValueError('Changed plan or protocol')
    reference, old = runner.reference(tok)
    if generate:
        if set(root.iterdir()) != {path, state.parent}:
            raise FileExistsError('Fresh plan required')
        model = runner.load_model()
    files, summary = {}, {}
    for name, batch in [('reference', reference), ('schedule', prompts)]:
        dest = root/(name+'.json')
        data = audit.pinned_json(dest, saved['files'][name]) if saved else runner.decode(model, tok, batch)
        summary[name] = study.verify_batch(tok, batch, data)
        if name == 'reference' and data['sequences'] != old:
            raise ValueError('Reference mismatch')
        if generate:
            study.save(dest, data)
        files[name] = audit.sha(dest)
        print(name, files[name], 'ended', sum(m['ended'] for m in summary[name]), flush=True)
    audit.check_files()
    if audit.sha(path) != pin or prepare(tok, state, plan['cuts'])[0] != plan:
        raise ValueError('Changed sources')
    if saved:
        if files != saved['files'] or summary != saved['summary']:
            raise ValueError('Changed output')
        for i, (row, seq, meta) in enumerate(zip(plan['rows'], data['sequences'], summary['schedule'], strict=True)):
            complete = meta['ended'] and meta['status'] == 'observed' and meta['body']
            body = study.receipt.split_output(tok, seq, True)['answer'] if complete else '---'
            print(i, row['question'].replace('\n', ' '), ' '.join(body.split()))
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
