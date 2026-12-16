"""Paired, unformatted DeepSeek answers with both statement and query polarity crossed."""
import argparse
from collections import Counter
from pathlib import Path
import time

from scripts import audit_spora_terminal_grid as base
from scripts.score_spora_terminal_grid import BOX, split_output
from scripts import score_spora_terminal_grid as scoring

runner, audit, study = base.runner, base.audit, base.study
GROUPS = (('航模展', '灯具展'), ('声乐汇演', '木偶剧专场'))


def rows():
    for group, pair in enumerate(GROUPS):
        for reverse in (0, 1):
            a, b = pair[::-1] if reverse else pair
            for positive in (0, 1):
                want, skip = (a, b) if positive == 0 else (b, a)
                status = {want: '我要去', skip: '我不去'}
                context = f'{a}那场{status[a]}，{b}那场{status[b]}。'
                for name in (want, skip):
                    yield dict(group=group, names=[a, b], expected=name,
                               question=context+status[name]+'的那场活动叫什么名字？')


def prepare(tok):
    cases = list(rows())
    prompts = list(study.receipt.prompts(tok, cases, True))
    if len(set(map(tuple, prompts))) != 16 or study.context.LIMIT != 512 or runner.CAP != 3560*1024**2:
        raise ValueError('Design or budget drift')
    for row, ids in zip(cases, prompts, strict=True):
        text = tok.apply_chat_template([dict(role='user', content=row['question'])],
                                       tokenize=False, add_generation_prompt=True)
        if '</think>' in text or tok.encode(text, add_special_tokens=False) != ids:
            raise ValueError('Unexpected model input')
    modules = (base, base.prior, scoring, runner, runner.loader, study, study.worlds, study.context,
               study.receipt, study.receipt.readout, audit)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules),
             runner.ROOT/'spora/chat_template_text.py', runner.ROOT/'spora/generation_trace.py']
    return dict(rows=cases, inputs=study.sha(prompts), code={p.name: audit.sha(p) for p in paths},
                model=audit.WEIGHT_SHA, synthetic=True, budget=512, batch=8, cap=runner.CAP, updates=0,
                review='Only complete answers. Primary: one distinct candidate name in body. Secondary: '
                       'one box containing exactly a candidate. Incomplete, multiple and absent separate. '
                       'Both correct under query, statement and name-order swaps. No tuning.'), prompts


def select(text, names, boxed):
    if text is None:
        return 'incomplete'
    if boxed:
        boxes = BOX.findall(text)
        if len(boxes) > 1:
            return 'multiple'
        return boxes[0].strip() if boxes and boxes[0].strip() in names else 'absent'
    found = [n for n in names if n in text]
    return found[0] if len(found) == 1 else 'multiple' if found else 'absent'


def grade(cases, answers, boxed):
    if cases != list(rows()):
        raise ValueError('Changed questions')
    results = []
    for row, text in zip(cases, answers, strict=True):
        selected = select(text, row['names'], boxed)
        if selected in row['names']:
            selected = 'correct' if selected == row['expected'] else 'wrong'
        results.append(selected)
    hits = [s == 'correct' for s in results]
    pairs = {label: sum(h and hits[i ^ mask] for i, h in enumerate(hits) if not i & flag)
             for label, flag, mask in [('query', 1, 1), ('statement', 2, 2), ('order', 4, 6)]}
    return dict(counts=dict(Counter(results)), pairs=pairs, positive=sum(hits[::2]), negative=sum(hits[1::2]),
                labels=results)


@base.prior.torch.inference_mode()
def run(root, generate=None, verify=None):
    started = time.perf_counter()
    tok = base.prior.setup()
    path, output = root/'plan.json', root/'result.json'
    plan, prompts = prepare(tok)
    if not generate and not verify:
        root.mkdir(exist_ok=False)
        study.save(path, plan)
        print('Plan', audit.sha(path))
        return
    saved = audit.pinned_json(output, verify) if verify else None
    pin = generate or saved['protocol']['plan']
    protocol = runner.manifest(pin)
    if (plan != audit.pinned_json(path, pin) or (saved and protocol != saved['protocol'])
            or protocol['allocator'] != 'garbage_collection_threshold:0.91'):
        raise ValueError('Changed plan or protocol')
    if generate and set(root.iterdir()) != {path}:
        raise FileExistsError('Expected a fresh sealed plan')
    reference, expected = runner.reference(tok)
    model = runner.load_model() if generate else None
    files, answers = {}, []
    for name, batch in dict(reference=reference, a=prompts[:8], b=prompts[8:]).items():
        dest = root/(name+'.json')
        data = audit.pinned_json(dest, saved['files'][name]) if saved else runner.decode(model, tok, batch)
        summary = study.verify_batch(tok, batch, data)
        if name == 'reference':
            if data['sequences'] != expected:
                raise ValueError('Reference mismatch')
        else:
            for sequence in data['sequences']:
                parsed = split_output(tok, sequence, True)
                answers.append(parsed['answer'] if parsed['ended'] and parsed['status'] == 'observed' else None)
        if generate:
            study.save(dest, data)
        files[name] = audit.sha(dest)
        print(name, 'ended', sum(m['ended'] for m in summary), flush=True)
    scores = {k: grade(plan['rows'], answers, k == 'box') for k in ('body', 'box')}
    audit.check_files()
    peak = saved['peak'] if saved else base.prior.torch.cuda.max_memory_allocated()
    if not 0 < peak <= runner.CAP or audit.sha(path) != pin or prepare(tok)[0] != plan:
        raise ValueError('Source or budget drift')
    if generate:
        study.save(output, dict(protocol=protocol, files=files, scores=scores,
                                seconds=time.perf_counter()-started, peak=peak))
        print('Result', audit.sha(output))
    elif files != saved['files'] or scores != saved['scores']:
        raise ValueError('Changed output')
    print(scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--generate')
    mode.add_argument('--verify')
    run(**vars(parser.parse_args()))
