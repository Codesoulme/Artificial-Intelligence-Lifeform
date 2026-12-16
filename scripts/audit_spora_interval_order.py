"""Paired natural answers, changing only the order of synthetic roster facts."""
import argparse
from pathlib import Path
import time

from scripts import audit_spora_membership_answers as parent

prior, runner, study, audit = parent.prior, parent.runner, parent.study, parent.audit
NAMES = (('雕版班', '织毯班'), ('油画班', '烙画班'))


def rows():
    for case, names in enumerate(NAMES):
        for target, name in enumerate(names):
            for scenario in ('first', 'second', 'gap', 'now'):
                now = scenario == 'now'
                gap = scenario == 'gap'
                mover = case if now else int(scenario == 'second')
                start = [(i, f'周一早上{n}在甲组。') for i, n in enumerate(names)]
                changes = [(mover, f'周二{names[mover]}转到乙组。')]
                if not now:
                    changes.append((mover, f'周三{names[mover]}转回甲组。'))
                end = [(i, f'周五{n}在{"乙" if now and i == mover else "甲"}组。')
                       for i, n in enumerate(names)]
                facts = start + ([] if gap else changes) + end
                intro = '仅有周一和周五的名单，中间记录缺失。' if gap else '本周名单和全部转组记录如下。'
                query = f'{name}周五在甲组吗？' if now else f'{name}从周一早上到周五一直都在甲组吗？'
                for order in ('time', 'entity'):
                    ordered = facts if order == 'time' else sorted(facts, key=lambda item: item[0])
                    question = '\n'.join([intro, *(text for _, text in ordered), query])
                    yield dict(case=case, target=target, scenario=scenario, order=order, question=question,
                               expected='U' if gap else 'N' if target == mover else 'Y')


def prepare(tok):
    cases = list(rows())
    ids = list(study.receipt.prompts(tok, cases, True))
    if len(set(map(tuple, ids))) != 32 or study.context.LIMIT != 512 or runner.CAP != 3560*1024**2:
        raise ValueError('Changed design or budget')
    for i, (row, seq) in enumerate(zip(cases, ids, strict=True)):
        text = tok.apply_chat_template([dict(role='user', content=row['question'])],
                                       tokenize=False, add_generation_prompt=True)
        if '</think>' in text or tok.encode(text, add_special_tokens=False) != seq:
            raise ValueError('Unexpected input')
        if i%2 and sorted(ids[i-1]) != sorted(seq):
            raise ValueError('Different input token multisets')
    modules = (parent, parent.grid, prior, runner, runner.loader, study, study.worlds, study.context,
               study.receipt, study.receipt.readout, audit)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules),
             runner.ROOT/'spora/chat_template_text.py', runner.ROOT/'spora/generation_trace.py']
    plan = dict(rows=cases, inputs=study.sha(ids), model=audit.WEIGHT_SHA, synthetic=True, publishable=False,
                code={p.name: audit.sha(p) for p in paths}, updates=0, budget=512, batch=8, cap=runner.CAP,
                review='Only complete native bodies. Final Y/N/U/A (unclear); record correct explicit restatement '
                       'of the departure and return, or both endpoint observations for gap, or target Friday group '
                       'for now. Strict requires correct verdict, sound sufficient explicit basis for the scope '
                       'and no invented facts. Count complete, correct and strict mover pairs and order switches. '
                       'Require more strict mover pairs, no lost strict item, no increase in truncations, and '
                       'at least one strict unknown and negative current answer. One run, no tuning or promotion.')
    return plan, {key: ids[i:i+8] for key, i in zip('abcd', range(0, 32, 8))}


@prior.torch.inference_mode()
def run(root, generate=None, verify=None):
    start = time.perf_counter()
    tok = prior.setup()
    plan, batches = prepare(tok)
    path, output = root/'plan.json', root/'result.json'
    if not generate and not verify:
        root.mkdir(exist_ok=False)
        study.save(path, plan)
        print('Plan', audit.sha(path))
        return
    saved = audit.pinned_json(output, verify) if verify else None
    pin = generate or saved['protocol']['plan']
    protocol = runner.manifest(pin)
    if (plan != audit.pinned_json(path, pin) or (saved and saved['protocol'] != protocol)
            or protocol['allocator'] != 'garbage_collection_threshold:0.91'):
        raise ValueError('Changed plan or protocol')
    if generate and set(root.iterdir()) != {path}:
        raise FileExistsError('Expected a fresh sealed plan')
    reference, expected = runner.reference(tok)
    model = runner.load_model() if generate else None
    result = dict(files={}, summary={})
    for group in ({'reference': reference}, batches):
        part = {k: {key: saved[k][key] for key in group} for k in result} if saved else None
        measured = prior.measure(root, tok, group, model, part)
        for k in result:
            result[k].update(measured[k])
        if 'reference' in group:
            data = audit.pinned_json(root/'reference.json', result['files']['reference'])
            if data['sequences'] != expected:
                raise ValueError('Reference mismatch')
    audit.check_files()
    peak = saved['peak'] if saved else prior.torch.cuda.max_memory_allocated()
    if not 0 < peak <= runner.CAP or audit.sha(path) != pin or prepare(tok)[0] != plan:
        raise ValueError('Source or budget drift')
    if generate:
        study.save(output, dict(result, protocol=protocol, peak=peak, seconds=time.perf_counter()-start))
        print('Result', audit.sha(output))
    elif any(saved[k] != value for k, value in result.items()):
        raise ValueError('Changed batch')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--generate')
    mode.add_argument('--verify')
    run(**vars(cli.parse_args()))
