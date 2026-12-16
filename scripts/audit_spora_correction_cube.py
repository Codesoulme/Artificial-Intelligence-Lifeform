"""Cross three report quantities in frozen single-day answers after a correction."""
import argparse
from itertools import product
import json
from pathlib import Path
import time

from scripts import audit_spora_temporal_natural_readout_20261215 as base
from scripts import score_spora_revision_views as scoring

runner, study, audit = base.runner, base.study, base.audit
FACTORS = ('old', 'other', 'current')
CASES = (
    ('小桐', '装好的信封', '个', (23, 27), (51, 56), (34, 38)),
    ('小岩', '印制的贴纸', '张', (34, 38), (51, 56), (23, 27)),
    ('小羽', '做好的风筝', '只', (46, 42), (31, 35), (68, 63)),
    ('小川', '灌装的墨水', '瓶', (68, 63), (31, 35), (46, 42)),
)
KEYS = list(product((0, 1), repeat=3))


def fixtures():
    for person, item, unit, *levels in CASES:
        if len(set(sum(levels, ()))) != 6:
            raise ValueError('Ambiguous value roles')
        for old, other, current in product(*levels):
            yield person, item, unit, old, other, current, (old + other, current + other)


def check_inputs(batch):
    # Every edge of the cube must change the same single position for that factor.
    inputs = dict(zip(KEYS, batch, strict=True))
    positions = set()
    for axis in range(3):
        edits = set()
        for key, left in inputs.items():
            if key[axis]:
                continue
            right = inputs[key[:axis] + (1,) + key[axis+1:]]
            delta = [(i, a, b) for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b]
            if len(delta) != 1:
                raise ValueError('Not a single-token change')
            edits.add(delta[0])
        if len(edits) != 1:
            raise ValueError('Inconsistent intervention')
        positions.add(edits.pop()[0])
    if len(positions) != 3:
        raise ValueError('Overlapping interventions')


def prepare(tok, histories):
    rows = []
    for case, events in zip(fixtures(), histories, strict=True):
        row, = (r for r in base.plans(case, events) if r['stage'] == 1 and r['kind'] == 'single'
                and r['mode'] == 'raw')
        values = dict(zip(FACTORS, case[3:6], strict=True))
        if row['expected'] != values['current'] or row['sources'] != ['丙']:
            raise ValueError('Read-only projection disagrees with the correction')
        rows.append(dict(row, unit=case[2], **values))
    prompts = list(base.receipt.prompts(tok, [{'question': row['text']} for row in rows], True))
    batches = [prompts[i:i+8] for i in range(0, len(prompts), 8)]
    if len(set(map(tuple, prompts))) != 32 or study.context.LIMIT != 512:
        raise ValueError('Unexpected cohort or budget')
    for batch in batches:
        check_inputs(batch)
    modules = (base, scoring, runner, runner.loader, study, base.derived, study.history.counts,
               study.repair, study.worlds, study.context, base.receipt, base.receipt.readout, audit)
    files = [Path(__file__), *(Path(m.__file__) for m in modules), base.ROOT/'spora/generation_trace.py',
             base.ROOT/'spora/chat_template_text.py', base.ROOT/'spora/research_count_status.py']
    plan = dict(histories=histories, rows=rows, inputs=study.sha(batches), model=audit.WEIGHT_SHA,
                sources={p.relative_to(base.ROOT).as_posix(): audit.sha(p) for p in files},
                synthetic=True, publishable=False, budget=512, batch=8, development=[0, 1], held=[2, 3],
                scoring='One natural generation. Unique boxed integer in complete answer only. '
                        'Report comparable, changed, both correct and exact role tracking per axis; '
                        'unresolved never count as stable or correct. No selection or resampling.')
    return plan, batches


def measures(rows, numbers):
    pairs = dict(zip(KEYS, zip(rows, numbers, strict=True), strict=True))
    result = {name: sum(n == r[name] for r, n in pairs.values()) for name in FACTORS}
    result['unresolved'] = numbers.count(None)
    result['all_correct'] = result['current'] == 8
    for axis, name in enumerate(FACTORS):
        comparable = changed = correct = follows = 0
        for key, (left, a) in pairs.items():
            if key[axis]:
                continue
            right, b = pairs[key[:axis] + (1,) + key[axis+1:]]
            if a is None or b is None:
                continue
            comparable += 1
            changed += a != b
            correct += a == left['current'] and b == right['current']
            follows += a == left[name] and b == right[name]
        result[name+'_pairs'] = dict(comparable=comparable, changed=changed, correct=correct, follows=follows)
    return result


def run(root, generate, verify):
    started = time.perf_counter()
    base.torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    path, result = root/'plan.json', root/'result.json'
    if not generate and not verify:
        plan, _ = prepare(tok, [base.build(case) for case in fixtures()])
        root.mkdir(exist_ok=False)
        study.save(path, plan)
        print('Plan', audit.sha(path))
        return
    saved = audit.pinned_json(result, verify) if verify else None
    pin = generate or saved['protocol']['plan']
    plan = audit.pinned_json(path, pin)
    expected, batches = prepare(tok, plan['histories'])
    protocol = runner.manifest(pin)
    if expected != plan or (verify and saved['protocol'] != protocol):
        raise ValueError('Changed inputs or protocol')
    check, old = runner.reference(tok)
    if generate:
        if set(root.iterdir()) != {path}:
            raise FileExistsError('Fresh plan required')
        model = runner.load_model()
    files, summary, scores = {}, {}, []
    for i, batch in enumerate([check, *batches]):
        out = root/f'batch-{i}.json'
        data = audit.pinned_json(out, saved['files'][out.name]) if verify else runner.decode(model, tok, batch)
        summary[out.name] = study.verify_batch(tok, batch, data)
        if not i and data['sequences'] != old:
            raise ValueError('Historical reference mismatch')
        if generate:
            study.save(out, data)
        files[out.name] = audit.sha(out)
        if i:
            rows = plan['rows'][8*(i-1):8*i]
            numbers = []
            for row, seq in zip(rows, data['sequences'], strict=True):
                parsed = base.receipt.split_output(tok, seq, True)
                valid = parsed['ended'] and parsed['status'] == 'observed' and parsed['answer']
                numbers.append(scoring.boxed(parsed['answer'], row['unit']) if valid else None)
            scores.append(measures(rows, numbers))
        print(out.name, files[out.name], flush=True)
    report = dict(protocol=protocol, files=files, summary=summary, scores=scores)
    if verify:
        if any(saved[k] != value for k, value in report.items()):
            raise ValueError('Changed measurements')
        print('Verified', saved['seconds'], saved['peak'], json.dumps(scores))
        return
    audit.check_files()
    if audit.sha(path) != pin or prepare(tok, plan['histories'])[0] != plan:
        raise ValueError('Changed sources')
    study.save(result, dict(report, seconds=time.perf_counter()-started, peak=base.torch.cuda.max_memory_allocated()))
    print('Result', audit.sha(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--generate')
    mode.add_argument('--verify')
    with base.torch.inference_mode():
        run(**vars(parser.parse_args()))
