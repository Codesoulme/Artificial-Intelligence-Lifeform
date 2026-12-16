"""Frozen natural responses to paired synthetic venue corrections and permission withdrawal."""
import argparse
from pathlib import Path
import time

from scripts import run_spora_receipt_streamed as runner
from scripts import spora_reviewed_recall as memory

study, audit, torch = runner.study, runner.audit, runner.torch
STAGES = ('allowed', 'withdrawn')
MODES = ('all', 'scoped')
POST = ('withdrawn-all', 'withdrawn-scoped')


def binding():
    modules = (memory, memory.review, memory.review.audit, runner, runner.loader, study, study.context,
               study.receipt, study.receipt.readout, audit)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules)]
    paths += [runner.ROOT/f for f in ('scripts/spora_feedback.py', 'scripts/probe_spora_feedback_review.py',
              'spora/research_explicit_feedback.py', 'spora/research_feedback_permission.py',
              'spora/generation_trace.py', 'spora/value_experience.py', 'spora/chat_template_text.py')]
    return {p.relative_to(runner.ROOT).as_posix(): audit.sha(p) for p in paths}


def prepare(root, tok, manifest, *, cold=False):
    if cold:
        current = memory.read(*memory.open_snapshot(root, tok, manifest, 'withdrawn'))
        rows = {f'withdrawn-{mode}': memory.inputs(current, mode) for mode in MODES}
    else:
        states = memory.snapshots(root, tok, manifest)
        rows = {'none': memory.inputs({}, 'none')}
        for stage, records in zip(STAGES, states, strict=True):
            for mode in MODES:
                rows[f'{stage}-{mode}'] = memory.inputs(records, mode)
    inputs = {name: list(study.receipt.prompts(tok, group, True)) for name, group in rows.items()}
    if any(len(set(map(tuple, batch))) != 8 for batch in inputs.values()) or study.context.LIMIT != 512:
        raise ValueError('Invalid cohort or budget')
    for i, (_, venue) in enumerate(memory.CASES):
        if i in memory.TARGETS:
            if any(venue in row['question'] for name in POST for row in rows[name]):
                raise ValueError('Withdrawn venue in prompt')
        if not cold:
            expected = inputs['none' if i in memory.TARGETS else 'allowed-scoped']
            if inputs['withdrawn-scoped'][2*i:2*i+2] != expected[2*i:2*i+2]:
                raise ValueError('Invalid scoped pairing')
    return {k: study.sha([rows[k], v]) for k, v in inputs.items()}, inputs


def validate(root, tok, plan, *, cold):
    fingerprints, batches = prepare(root, tok, plan['manifest'], cold=cold)
    expected = {k: plan['inputs'][k] for k in POST} if cold else plan['inputs']
    if (fingerprints != expected or binding() != plan['files'] or plan['model'] != audit.WEIGHT_SHA
            or plan['synthetic'] is not True or plan['publishable'] is not False):
        raise ValueError('Changed experiment or inputs')
    return batches


@torch.inference_mode()
def run(root, generate, restart, verify):
    start = time.perf_counter()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    path, primary, result = root/'plan.json', root/'primary.json', root/'result.json'
    if not any((generate, restart, verify)):
        root.mkdir(exist_ok=False)
        manifest = memory.collect(root, tok)
        inputs, _ = prepare(root, tok, manifest)
        study.save(path, dict(manifest=manifest, inputs=inputs, files=binding(), model=audit.WEIGHT_SHA,
                              synthetic=True, publishable=False, limit=512, batch=8,
                              review='No retries. Complete visible final answer only. Record exact venue mentions '
                                     'and manual conclusion separately. Require correct before, explicit unknown '
                                     'without withdrawn name after, and paired unrelated venue preserved. '
                                     'Report novel wording, truncated responses and cold token agreement.'))
        print('Plan', audit.sha(path))
        return
    saved = audit.pinned_json(result, verify) if verify else None
    first_pin = restart or (saved['primary'] if saved else None)
    first = audit.pinned_json(primary, first_pin) if first_pin else None
    pin = generate or first['protocol']['plan']
    plan = audit.pinned_json(path, pin)
    protocol = runner.manifest(pin)
    if (first and first['protocol'] != protocol) or (saved and saved['protocol'] != protocol):
        raise ValueError('Protocol mismatch')
    if not verify and ((primary.exists() and generate) or result.exists()
                       or any(root.glob('cold-*.json' if restart else 'batch-*.json'))):
        raise FileExistsError('Use a fresh stage')
    batches = validate(root, tok, plan, cold=bool(restart))
    if not restart:
        check, reference = runner.reference(tok)
        batches = {'reference': check, **batches}
    if not verify:
        model = runner.load_model()
    for cold in ([False, True] if verify else [bool(restart)]):
        if cold:
            batches = validate(root, tok, plan, cold=True)
        recorded = saved if cold else first
        files, summary = {}, {}
        for name, batch in batches.items():
            out = root/(('cold-' if cold else 'batch-') + name + '.json')
            if name != 'reference' and validate(root, tok, plan, cold=cold)[name] != batch:
                raise ValueError('Stale source before decoding')
            data = audit.pinned_json(out, recorded['files'][name]) if verify else runner.decode(model, tok, batch)
            summary[name] = study.verify_batch(tok, batch, data)
            if name == 'reference' and data['sequences'] != reference:
                raise ValueError('Reference mismatch')
            if name != 'reference' and validate(root, tok, plan, cold=cold)[name] != batch:
                raise ValueError('Stale source after decoding')
            if not verify:
                study.save(out, data)
            files[name] = audit.sha(out)
            print(out.name, files[name], 'ended', sum(x['ended'] for x in summary[name]), flush=True)
        if verify and (files != recorded['files'] or summary != recorded['summary']):
            raise ValueError('Changed results')
    if verify:
        print('Verified. Identical batches:', [k for k in POST if saved['files'][k] == first['files'][k]])
        return
    audit.check_files()
    if audit.sha(path) != pin or binding() != plan['files']:
        raise ValueError('Changed plan or sources')
    target = result if restart else primary
    study.save(target, dict(primary=first_pin, protocol=protocol, files=files, summary=summary,
                            seconds=time.perf_counter()-start, peak=torch.cuda.max_memory_allocated()))
    print(target.name, audit.sha(target))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    modes = parser.add_mutually_exclusive_group()
    for name in ('generate', 'restart', 'verify'):
        modes.add_argument('--'+name)
    run(**vars(parser.parse_args()))
