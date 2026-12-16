"""Replay the sealed session-owner batches once at a larger output limit."""
import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path
import time

from scripts import audit_spora_ui_receipt_owner as parent
from scripts import score_spora_ui_receipt_owner as scorer

runner, study, audit, torch = parent.runner, parent.study, parent.audit, parent.torch
OLD = runner.ROOT/'runs/research/spora-ui-receipt-owner-v1-20261216'
PIN = '5c73b48c2564abfc517f7d4ea481590658b0029390ace47a8ad4190cdba8cd29'
LIMIT = 1024


@contextmanager
def extended():
    # Both the generator and sequence validator read this setting. Only the
    # isolated replay process changes it, never the sealed parent scripts.
    if study.context.LIMIT != 512 or study.worlds.context is not study.context:
        raise ValueError('Unexpected parent limit or validator')
    study.context.LIMIT = LIMIT
    try:
        yield
    finally:
        study.context.LIMIT = 512


def compare(old, new, eos):
    if old['prefill'] != new['prefill'] or len(old['sequences']) != 8:
        raise ValueError('Changed prefill or batch size')
    completed, extra = 0, 0
    for i, (a, b) in enumerate(zip(old['sequences'], new['sequences'], strict=True)):
        if a[-1] == eos:
            if a != b:
                raise ValueError(f'Completed answer changed at row {i}')
        elif len(a) != 512 or len(b) <= len(a) or b[:len(a)] != a:
            raise ValueError(f'Missing extension or prefix mismatch at row {i}')
        else:
            completed += b[-1] == eos
            extra += len(b)-len(a)
    return dict(newly_ended=completed, extra_tokens=extra)


def prepare(tok):
    original = audit.pinned_json(OLD/'result.json', PIN)
    pin = original['protocol']['plan']
    plan, batches = parent.prepare(tok)
    if (audit.pinned_json(OLD/'plan.json', pin) != plan or original['protocol'] != runner.manifest(pin)
            or runner.CAP != 3560*1024**2):
        raise ValueError('Changed original protocol')
    prompts, expected = runner.reference(tok)
    inputs = dict(reference=prompts, a=batches[0], b=batches[1])
    old = {}
    for name, batch in inputs.items():
        data = old[name] = audit.pinned_json(OLD/(name+'.json'), original['files'][name])
        if study.verify_batch(tok, batch, data) != original['summary'][name]:
            raise ValueError('Original batch summary changed')
    if old['reference']['sequences'] != expected:
        raise ValueError('Changed historical reference')
    paths = [Path(__file__), Path(parent.__file__), Path(scorer.__file__), runner.ROOT/'spora/generation_trace.py']
    return dict(plan, budget=LIMIT, parent=PIN, parent_plan=pin, reference_limit=512,
                replay_sources={p.name: audit.sha(p) for p in paths}), inputs, old


@torch.inference_mode()
def run(root, generate, verify):
    start = time.perf_counter()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    plan, batches, old = prepare(tok)
    path, result = root/'plan.json', root/'result.json'
    if not generate and not verify:
        root.mkdir(exist_ok=False)
        study.save(path, plan)
        print('Plan', audit.sha(path))
        return
    saved = audit.pinned_json(result, verify) if verify else None
    pin = generate or saved['protocol']['plan']
    protocol = runner.manifest(pin)
    if audit.pinned_json(path, pin) != plan or (verify and saved['protocol'] != protocol):
        raise ValueError('Changed replay protocol')
    if generate:
        if set(root.iterdir()) != {path}:
            raise FileExistsError('Fresh plan required')
        model = runner.load_model()
    files, summary, changes, answers = {}, {}, {}, []
    for name, batch in batches.items():
        out = root/(name+'.json')
        with extended() if name != 'reference' else nullcontext():
            data = audit.pinned_json(out, saved['files'][name]) if verify else runner.decode(model, tok, batch)
            summary[name] = study.verify_batch(tok, batch, data)
        if name == 'reference':
            if data != old[name]:
                raise ValueError('Reference changed')
        else:
            changes[name] = compare(old[name], data, tok.eos_token_id)
            answers.extend(data['sequences'])
        if generate:
            if torch.cuda.max_memory_allocated() > runner.CAP:
                raise MemoryError('Budget exceeded')
            study.save(out, data)
        files[name] = audit.sha(out)
        print(name, files[name], changes.get(name, 'matched'), flush=True)
    report = dict(protocol=protocol, files=files, summary=summary, changes=changes)
    if verify:
        if any(saved[k] != v for k, v in report.items()) or not 0 < saved['peak'] <= runner.CAP:
            raise ValueError('Changed results or budget exceeded')
        for row, seq in zip(plan['rows'], answers, strict=True):
            parsed = study.receipt.split_output(tok, seq, True)
            visible = parsed['ended'] and parsed['status'] == 'observed' and parsed['answer'].strip()
            print(row['case'], row['stage'], ' '.join(visible.split()) if visible else '---')
        return
    audit.check_files()
    if audit.sha(path) != pin or prepare(tok)[0] != plan:
        raise ValueError('Changed inputs or source files')
    study.save(result, dict(report, seconds=time.perf_counter()-start, peak=torch.cuda.max_memory_allocated()))
    print('Result', audit.sha(result))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--generate')
    mode.add_argument('--verify')
    run(**vars(cli.parse_args()))
