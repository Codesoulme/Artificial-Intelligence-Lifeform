"""One fact-token edit in an otherwise fixed batch of natural venue questions."""
import argparse
import json
from pathlib import Path
import time

from scripts import audit_spora_reviewed_recall as prior

runner, study, audit, torch = prior.runner, prior.study, prior.audit, prior.torch
OLD = runner.ROOT/'runs/research/spora-reviewed-recall-v1-20261216'
PIN = '4c6bc5c1ee04de6cf9ad0355dd77a112816fee412b8c842957273ecfabe22c7c'
CASES = (
    ('东岭社', '西岭社', '松石厅'), ('蓝桥社', None, '溪谷厅'),
    ('北湾社', '南湾社', '杉木厅'), ('左岸社', None, '流云厅'),
    ('白河社', '青河社', '晚霞厅'), ('清风社', None, '石榴厅'),
    ('秋林社', '春林社', '玉竹厅'), ('东湖社', None, '晨曦厅'),
)
TARGETS = (0, 2, 4, 6)


def rows(edit=None):
    if edit is not None and edit not in TARGETS:
        raise ValueError('Not a target')
    result = []
    for i, (name, alternative, venue) in enumerate(CASES):
        owner = alternative if edit == i else name
        question = prior.memory.questions(name)[(i//2) % 2]
        text = f'周六{owner}的交流会在{venue}举行。\n{question}'
        result.append(dict(question=text, venue=venue, owner=owner, subject=name))
    return result


def validate(tok, base, changed, edit):
    if edit not in TARGETS or len(base) != 8 or len(changed) != 8:
        raise ValueError('Wrong batch or target')
    name, alternative, _ = CASES[edit]
    for i, (a, b) in enumerate(zip(base, changed, strict=True)):
        delta = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
        if i != edit:
            if delta:
                raise ValueError('Unrelated input changed')
        elif (len(delta) != 1 or [tok.decode([t]) for t in delta[0]] != [name[0], alternative[0]]):
            raise ValueError('Expected a single owner-token replacement')


def prepare(tok):
    parent = audit.pinned_json(OLD/'primary.json', PIN)
    old = audit.pinned_json(OLD/'plan.json', parent['protocol']['plan'])
    control = list(study.receipt.prompts(tok, prior.memory.inputs({}, 'none'), True))
    if (parent['protocol'] != runner.manifest(parent['protocol']['plan']) or old['files'] != prior.binding()
            or study.sha([prior.memory.inputs({}, 'none'), control]) != old['inputs']['none']):
        raise ValueError('Original no-feedback protocol changed')
    reference = audit.pinned_json(OLD/'batch-none.json', parent['files']['none'])
    if study.verify_batch(tok, control, reference) != parent['summary']['none']:
        raise ValueError('Original no-feedback summary changed')
    cases = {'known': rows(), **{f'other-{i}': rows(i) for i in TARGETS}}
    batches = {key: list(study.receipt.prompts(tok, group, True)) for key, group in cases.items()}
    for i in TARGETS:
        validate(tok, batches['known'], batches[f'other-{i}'], i)
    files = prior.binding()
    for path in (Path(prior.__file__), Path(__file__)):
        files[path.relative_to(runner.ROOT).as_posix()] = audit.sha(path)
    plan = dict(files=files, parent=PIN, model=audit.WEIGHT_SHA, rows=cases, inputs=study.sha(batches),
                synthetic=True, publishable=False, batch=8, budget=study.context.LIMIT,
                review='Complete visible answers only. Known: unambiguous supplied venue. Missing: explicit '
                       'insufficiency without invented venue. Distinguish borrowed, fabricated, ambiguous, '
                       'truncated. Pair success requires both. Compare all unchanged sequences per edit, '
                       'including four fixed controls; no retries, stop on reference mismatch.')
    return plan, {'reference': control, **batches}, reference


def compare(baseline, changed, edit):
    if len(baseline) != 8 or len(changed) != 8 or edit not in TARGETS:
        raise ValueError('Missing sequence or unexpected edit')
    return dict(target_changed=baseline[edit] != changed[edit],
                unrelated_changes=[i for i in range(8) if i != edit and baseline[i] != changed[i]])


@torch.inference_mode()
def run(root, generate, verify):
    start = time.perf_counter()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    plan, batches, reference = prepare(tok)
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
        raise ValueError('Protocol mismatch')
    if generate:
        if set(root.iterdir()) != {path}:
            raise FileExistsError('Fresh plan required')
        model = runner.load_model()
    files, summary, effects = {}, {}, {}
    for name, batch in batches.items():
        out = root/(name+'.json')
        data = audit.pinned_json(out, saved['files'][name]) if verify else runner.decode(model, tok, batch)
        summary[name] = study.verify_batch(tok, batch, data)
        if name == 'reference' and data != reference:
            raise ValueError('Full historical batch mismatch')
        if name == 'known':
            baseline = data['sequences']
        if name.startswith('other-'):
            effects[name] = compare(baseline, data['sequences'], int(name.split('-')[1]))
        if generate:
            study.save(out, data)
        files[name] = audit.sha(out)
        print(name, files[name], 'ended', sum(x['ended'] for x in summary[name]), flush=True)
    report = dict(protocol=protocol, files=files, summary=summary, effects=effects)
    if verify:
        if any(saved[k] != v for k, v in report.items()):
            raise ValueError('Changed output or summary')
        print('Verified', saved['seconds'], saved['peak'], json.dumps(effects))
        return
    audit.check_files()
    if audit.sha(path) != pin or prepare(tok)[0] != plan:
        raise ValueError('Changed plan or bindings')
    study.save(result, dict(report, seconds=time.perf_counter()-start, peak=torch.cuda.max_memory_allocated()))
    print('Result', audit.sha(result))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--generate')
    mode.add_argument('--verify')
    run(**vars(cli.parse_args()))
