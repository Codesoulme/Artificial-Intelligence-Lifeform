"""Cross person and knowledge cutoff on a shared, fully visible synthetic register."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import time

from scripts import run_spora_receipt_streamed as runner
from scripts.score_spora_revision_views import boxed
from spora.generation_trace import split_output
from spora.research_bitemporal_repair import RepairBook


study, audit = runner.study, runner.audit
DAY = '2026-04-05'
DATES = ('2026-04-06', '2026-04-08')
CASES = (
    (('小安', '小禾'), '折好的纸船', '只', ((32, 57), (49, 26))),
    (('小青', '小冬'), '缝好的布袋', '个', ((68, 24), (35, 71))),
    (('小晴', '小岩'), '剪好的窗花', '张', ((45, 72), (61, 38))),
    (('小江', '小乔'), '串好的手链', '条', ((73, 36), (28, 54))),
)


def records(case):
    names, item, unit, values = CASES[case]
    for stage in range(2):
        first = (case >> stage) & 1
        for person in (first, 1-first):
            yield f'r{stage}{person}', dict(entity=names[person], field=item+unit,
                observed=DATES[stage], effective=DAY, value=str(values[stage][person]),
                source='user_statement', action='report', target=None, basis=None, signal=None)


def history(case):
    book = RepairBook(lambda *_: 'change')
    for key, request in records(case):
        book.submit(key, **request)
    return book.ledger.ledger_events


def questions(case, events):
    names, item, unit, values = CASES[case]
    book = RepairBook.replay(events, lambda *_: 'change', mode='full')
    lines = []
    for (key, request), event in zip(records(case), events, strict=True):
        if event['event_id'] != key or event['payload']['request'] != request:
            raise ValueError('Changed register')
        verb = '登记为' if request['observed'] == DATES[0] else '更正为'
        lines.append(f"{request['observed']}，{request['entity']}在{DAY}{item}的数量{verb}{request['value']}{unit}。")
    for stage, person in product(range(2), repeat=2):
        name, cutoff = names[person], DATES[stage]
        source = book.observation(name, item+unit, on=DAY, known_by=cutoff,
                                  through_hash=events[-1]['event_hash'])
        if not source or (source.event, int(source.value)) != (f'r{stage}{person}', values[stage][person]):
            raise ValueError('Unexpected source')
        question = f'截至{cutoff}当天结束，登记簿上{name}在{DAY}{item}的数量是多少{unit}？'
        yield dict(case=case, stage=stage, person=person, source=source.event, expected=int(source.value),
                   receipt=events[-1]['event_hash'], question='\n'.join([*lines, question]))


def classify(row, number):
    values = CASES[row['case']][3]
    for stage, person in product(range(2), repeat=2):
        if number == values[stage][person]:
            return ('correct', 'person', 'version', 'both')[2*(stage != row['stage']) + (person != row['person'])]
    return 'unresolved' if number is None else 'other'


def scores(rows, numbers):
    counts = [Counter(), Counter()]
    correct = set()
    for row, number in zip(rows, numbers, strict=True):
        label = classify(row, number)
        counts[row['stage']][label] += 1
        if label == 'correct':
            correct.add((row['case'], row['stage'], row['person']))
    pairs = list(product(range(4), range(2)))
    return dict(original=dict(counts[0]), revised=dict(counts[1]),
                across_time=sum(all((i, s, p) in correct for s in range(2)) for i, p in pairs),
                across_people=sum(all((i, s, p) in correct for p in range(2)) for i, s in pairs),
                full=sum(all((i, s, p) in correct for s, p in product(range(2), repeat=2)) for i in range(4)))


def prepare(tok, histories):
    rows = [row for i, events in zip(range(4), histories, strict=True) for row in questions(i, events)]
    prompts = list(study.receipt.prompts(tok, [dict(question=r['question']) for r in rows], True))
    if len(set(map(tuple, prompts))) != 16:
        raise ValueError('Expected sixteen distinct prompts')
    for row, prompt in zip(rows, prompts, strict=True):
        row['prompt'] = study.sha(prompt)
    modules = (runner, runner.loader, study, study.worlds, study.context, study.receipt,
               study.receipt.readout, audit, study.repair)
    paths = [Path(__file__), Path(__file__).with_name('score_spora_revision_views.py'),
             *(Path(m.__file__) for m in modules)]
    plan = dict(synthetic=True, weights=audit.WEIGHT_SHA, histories=histories, rows=rows,
                sources={p.name: audit.sha(p) for p in paths}, budget=study.context.LIMIT,
                scoring='Single boxed integer in complete observed final answer. Report entity, '
                        'version, both, other and unresolved errors, paired and all four correct. '
                        'No retries, no arithmetic or generation constraints.')
    return plan, prompts


@runner.torch.inference_mode()
def run(root, prepare_only=False, generate=None, verify=None):
    start = time.perf_counter()
    runner.torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    path, output = root/'plan.json', root/'result.json'
    if prepare_only:
        plan, _ = prepare(tok, [history(i) for i in range(4)])
        root.mkdir(exist_ok=False)
        study.save(path, plan)
        print('Plan', audit.sha(path))
        return
    saved = audit.pinned_json(output, verify) if verify else None
    pin = generate or saved['protocol']['plan']
    protocol = runner.manifest(pin)
    plan = audit.pinned_json(path, pin)
    expected, prompts = prepare(tok, plan['histories'])
    if expected != plan or (saved and saved['protocol'] != protocol):
        raise ValueError('Changed plan or protocol')
    reference, old = runner.reference(tok)
    if generate:
        if set(root.iterdir()) != {path}:
            raise FileExistsError('Fresh plan required')
        model = runner.load_model()
    files, summary, numbers = {}, {}, []
    for name, batch in [('reference', reference), ('a', prompts[:8]), ('b', prompts[8:])]:
        dest = root/(name+'.json')
        data = audit.pinned_json(dest, saved['files'][name]) if saved else runner.decode(model, tok, batch)
        summary[name] = study.verify_batch(tok, batch, data)
        if name == 'reference':
            if data['sequences'] != old:
                raise ValueError('Reference mismatch')
        else:
            for seq, meta in zip(data['sequences'], summary[name], strict=True):
                row = plan['rows'][len(numbers)]
                body = split_output(tok, seq, True)['answer']
                complete = meta['ended'] and meta['status'] == 'observed' and meta['body']
                numbers.append(boxed(body, CASES[row['case']][2]) if complete else None)
        if generate:
            study.save(dest, data)
        files[name] = audit.sha(dest)
        print(name, files[name], flush=True)
    audit.check_files()
    if audit.sha(path) != pin or prepare(tok, plan['histories'])[0] != plan:
        raise ValueError('Changed sources')
    metrics = scores(plan['rows'], numbers)
    print(metrics)
    result = dict(protocol=protocol, files=files, summary=summary, numbers=numbers, scores=metrics)
    if saved:
        if any(saved[k] != v for k, v in result.items()):
            raise ValueError('Changed output or score')
        print('Verified')
        return
    study.save(output, dict(result, seconds=time.perf_counter()-start, peak=runner.torch.cuda.max_memory_allocated()))
    print('Result', audit.sha(output))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', dest='prepare_only', action='store_true')
    action.add_argument('--generate')
    action.add_argument('--verify')
    run(**vars(cli.parse_args()))
