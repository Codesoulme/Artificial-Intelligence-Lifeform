"""Single prefix-preserving replay of the mention answers with 256 extra tokens."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

from scripts import audit_spora_mention_answers as parent
from scripts import audit_spora_ui_receipt_budget as budget

runner, audit, study = parent.runner, parent.audit, parent.study
SOURCE = runner.ROOT/'runs/research/spora-mention-answers-v1-20261216'
PIN = 'fe73e21ff35973f7139dc018602f213e45f24c5e7e361729ad9746eb21366a84'
LIMIT = 768


@contextmanager
def length(limit):
    if study.context.LIMIT != 512 or study.worlds.context is not study.context:
        raise ValueError('Unexpected length setting')
    study.context.LIMIT = limit
    try:
        yield
    finally:
        study.context.LIMIT = 512


def prepare(tok):
    original = audit.pinned_json(SOURCE/'result.json', PIN)
    pin = original['protocol']['plan']
    plan, prompts = parent.prepare(tok)
    if plan != audit.pinned_json(SOURCE/'plan.json', pin) or runner.manifest(pin) != original['protocol']:
        raise ValueError('Unexpected parent run')
    reference, expected = runner.reference(tok)
    batches = dict(reference=reference, a=prompts[:8], b=prompts[8:])
    old = {}
    for name, batch in batches.items():
        old[name] = audit.pinned_json(SOURCE/(name+'.json'), original['files'][name])
        study.verify_batch(tok, batch, old[name])
    if old['reference']['sequences'] != expected:
        raise ValueError('Reference mismatch')
    return dict(plan, budget=LIMIT, parent=PIN, replay=audit.sha(Path(__file__)),
                check=audit.sha(Path(budget.__file__)), reference_limit=512), batches, old


def assess(tok, rows, sequences):
    answers = []
    for seq in sequences:
        item = parent.split_output(tok, seq, True)
        answers.append(item['answer'] if item['ended'] and item['status'] == 'observed' else None)
    scores = {k: parent.grade(rows, answers, k == 'box') for k in ('body', 'box')}
    scores['complete_pairs'] = {name: sum(answers[i] is not None and answers[i ^ mask] is not None
                                         for i in range(16) if not i & flag)
                                for name, flag, mask in [('query', 1, 1), ('statement', 2, 2), ('order', 4, 6)]}
    return scores, answers


@runner.torch.inference_mode()
def run(root, generate=None, verify=None):
    started = perf_counter()
    tok = parent.base.prior.setup()
    path, result = root/'plan.json', root/'result.json'
    plan, batches, old = prepare(tok)
    if not generate and not verify:
        root.mkdir(exist_ok=False)
        study.save(path, plan)
        print('Plan', audit.sha(path))
        return
    saved = audit.pinned_json(result, verify) if verify else None
    pin = generate or saved['protocol']['plan']
    protocol = runner.manifest(pin)
    if plan != audit.pinned_json(path, pin) or (saved and saved['protocol'] != protocol):
        raise ValueError('Replay protocol drift')
    if generate and set(root.iterdir()) != {path}:
        raise FileExistsError('Fresh plan required')
    model = runner.load_model() if generate else None
    files, summary, changes, sequences = {}, {}, {}, []
    for name, batch in batches.items():
        dest = root/(name+'.json')
        with length(512 if name == 'reference' else LIMIT):
            data = audit.pinned_json(dest, saved['files'][name]) if saved else runner.decode(model, tok, batch)
            summary[name] = study.verify_batch(tok, batch, data)
        if name == 'reference':
            if data != old[name]:
                raise ValueError('Changed reference')
        else:
            changes[name] = budget.compare(old[name], data, tok.eos_token_id)
            sequences.extend(data['sequences'])
        if generate:
            study.save(dest, data)
        files[name] = audit.sha(dest)
        print(name, changes.get(name, 'matched'), flush=True)
    scores, answers = assess(tok, plan['rows'], sequences)
    audit.check_files()
    peak = saved['peak'] if verify else runner.torch.cuda.max_memory_allocated()
    if not 0 < peak <= runner.CAP or prepare(tok)[0] != plan or audit.sha(path) != pin:
        raise ValueError('Source or budget drift')
    report = dict(protocol=protocol, files=files, summary=summary, changes=changes, peak=peak, scores=scores)
    if generate:
        study.save(result, dict(report, seconds=perf_counter()-started))
        print('Result', audit.sha(result))
    elif any(v != saved[k] for k, v in report.items()):
        raise ValueError('Replayed results differ')
    else:
        for i, text in enumerate(answers):
            if text:
                print(i, ' '.join(text.split()))
    print(scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--generate')
    mode.add_argument('--verify')
    run(**vars(parser.parse_args()))
