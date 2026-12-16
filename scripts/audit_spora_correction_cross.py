"""Held-out check: cross value assignment, distractor side and report order."""
import argparse
from itertools import product
import json
from pathlib import Path
import time

from scripts import audit_spora_correction_cube as prior

base, study, audit, runner = prior.base, prior.study, prior.audit, prior.runner
CASES = (
    ('小言', '抄写的诗稿', '页', 32, 58, 17, 77),
    ('小珂', '冲印的明信片', '张', 41, 69, 21, 81),
    ('小枫', '编织的围巾', '条', 36, 54, 16, 76),
    ('小晴', '组装的闹钟', '台', 45, 62, 25, 85),
)
AXES = ('swap', 'high', 'reverse')
RULES = ('current', 'old', 'other', 'first', 'last', 'far', 'near', 'smaller', 'larger')


def fixtures():
    for person, item, unit, a, b, low, high in CASES:
        if not low < a < b < high or low % 10 != high % 10:
            raise ValueError('Expected distractors on opposite sides')
        for (old, current), other in product(((a, b), (b, a)), (low, high)):
            yield person, item, unit, old, other, current, (old + other, current + other)


def views(case, events):
    row, = (r for r in base.plans(case, events) if r['stage'] and r['kind'] == 'single' and r['mode'] == 'raw')
    old, other, current = case[3:6]
    if row['expected'] != current or row['sources'] != ['丙']:
        raise ValueError('Unexpected effective source')
    question = row['text'].splitlines()[-1]
    near, far = sorted((old, current), key=lambda n: abs(n-other))
    for reverse in (False, True):
        shown = events[::-1] if reverse else events
        text = base.evidence(shown, case[2], 'raw') + '\n' + question
        yield dict(row, text=text, unit=case[2], old=old, other=other, current=current,
                   swap=old > current, high=other > max(old, current), reverse=reverse,
                   first=current if reverse else old, last=old if reverse else current,
                   smaller=min(old, current), larger=max(old, current), near=near, far=far)


def paired(rows):
    by_key = {tuple(r[k] for k in AXES): i for i, r in enumerate(rows)}
    if len(rows) != 8 or set(by_key) != set(product((False, True), repeat=3)):
        raise ValueError('Missing or duplicate condition')
    for axis, name in enumerate(AXES):
        for key, i in by_key.items():
            if not key[axis]:
                yield name, i, by_key[key[:axis] + (True,) + key[axis+1:]]


def validate(rows, prompts):
    if len(prompts) != 8 or len({len(p) for p in prompts}) != 1:
        raise ValueError('Unmatched prompt lengths')
    for axis, i, j in paired(rows):
        a, b = rows[i], rows[j]
        lines = a['text'].splitlines()
        if axis == 'reverse':
            if (b['text'].splitlines() != lines[:3][::-1] + lines[3:] or a['receipt'] != b['receipt']
                    or a['expected'] != b['expected']):
                raise ValueError('Order must not change evidence')
        else:
            changed = sum(x != y for x, y in zip(prompts[i], prompts[j], strict=True))
            expected = 1 if axis == 'high' else 2 * sum(x != y for x, y in zip(str(a['old']), str(a['current'])))
            if changed != expected:
                raise ValueError('Unexpected quantity token changes')


def prepare(tok, histories):
    rows = [row for case, events in zip(fixtures(), histories, strict=True) for row in views(case, events)]
    prompts = list(base.receipt.prompts(tok, [{'question': r['text']} for r in rows], True))
    if len(set(map(tuple, prompts))) != 32 or study.context.LIMIT != 512:
        raise ValueError('Unexpected inputs or budget')
    batches = []
    for i in range(0, len(rows), 8):
        validate(rows[i:i+8], prompts[i:i+8])
        batches.append(prompts[i:i+8])
    modules = (prior, prior.scoring, base, runner, runner.loader, study, base.derived, study.history.counts,
               study.repair, study.worlds, study.context, base.receipt, base.receipt.readout, audit)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules), base.ROOT/'spora/generation_trace.py',
             base.ROOT/'spora/chat_template_text.py', base.ROOT/'spora/research_count_status.py']
    return dict(histories=histories, rows=rows, inputs=study.sha(batches), model=audit.WEIGHT_SHA,
                sources={p.relative_to(base.ROOT).as_posix(): audit.sha(p) for p in paths},
                synthetic=True, publishable=False, budget=512, batch=8, rules=list(RULES),
                scoring='Held out, no retries. Unique boxed integer in complete visible answer. '
                        'Count each rule match, changed and both correct per comparable pair. '
                        'Report incomplete separately, no imputation. Compare both orders.'), batches


def measures(rows, numbers):
    matched = {rule: sum(r[rule] == n for r, n in zip(rows, numbers, strict=True)) for rule in RULES}
    result = dict(matches=matched, unresolved=numbers.count(None), numbers=numbers)
    for axis in AXES:
        pairs = [(i, j) for name, i, j in paired(rows) if axis == name and None not in (numbers[i], numbers[j])]
        result[axis] = dict(comparable=len(pairs), changed=sum(numbers[i] != numbers[j] for i, j in pairs),
                            correct=sum((numbers[i], numbers[j]) == (rows[i]['current'], rows[j]['current'])
                                        for i, j in pairs))
    return result


@base.torch.inference_mode()
def run(root, generate, verify):
    start = time.perf_counter()
    base.torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    path, result = root/'plan.json', root/'result.json'
    if not generate and not verify:
        plan, _ = prepare(tok, [base.build(c) for c in fixtures()])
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
                numbers.append(prior.scoring.boxed(parsed['answer'], row['unit']) if valid else None)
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
    study.save(result, dict(report, seconds=time.perf_counter()-start, peak=base.torch.cuda.max_memory_allocated()))
    print('Result', audit.sha(result))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--generate')
    mode.add_argument('--verify')
    run(**vars(cli.parse_args()))
