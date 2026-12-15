"""Compare single-day and derived answers before and after late corrections."""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_spora_receipt_streamed as runner
from spora import research_derived_projection as derived

study, audit, torch = runner.study, runner.audit, runner.torch
receipt = study.receipt
DAYS = ('2026-03-11', '2026-03-12')
LATE = '2026-03-14'
# Person, activity, unit, first day, second day, correction, hand-checked totals.
CASES = (
    ('小岚', '寄出的包裹', '件', 13, 8, 19, (21, 27)),
    ('小禾', '装好的果汁', '箱', 15, 6, 7, (21, 13)),
    ('小原', '整理的样本', '份', 24, 9, 30, (33, 39)),
    ('小青', '加工的零件', '个', 16, 7, 5, (23, 12)),
)
MODES = ('raw', 'attributed')
QUESTIONS = ('single', 'sum')


def build(case):
    person, activity, unit, first, second, revised, _ = case
    book = study.repair.RepairBook(receipt.distinct)
    for name, day, received, value in [('甲', DAYS[0], DAYS[1], first), ('乙', DAYS[1], DAYS[1], second),
                                       ('丙', DAYS[0], LATE, revised)]:
        book.submit(name, person+activity, derived.count_field(unit), received, source='user_statement',
                    action='report', effective=day, value=str(value))
    return book.ledger.ledger_events


def evidence(prefix, unit, mode):
    lines = []
    for event in prefix:
        req = event['payload']['request']
        tag = f"【记录{event['event_id']}】" if mode == 'attributed' else ''
        action = '更正为' if event['event_id'] == '丙' else '为'
        lines.append(f"{tag}{req['observed']}收到消息，{req['effective']}{req['entity']}共计{action}{req['value']}{unit}。")
    return '\n'.join(lines)


def plans(case, events):
    person, activity, unit, first, second, revised, totals = case
    if [(e['event_id'], e['payload']) for e in events] != [(e['event_id'], e['payload']) for e in build(case)]:
        raise ValueError('Changed fixture')
    book = study.repair.RepairBook.replay(events, receipt.distinct)
    sources = {'first': (person+activity, DAYS[0]), 'second': (person+activity, DAYS[1])}
    rules = {'sum': ('first', '+', 'second')}
    view = derived.CountProjection(book, unit, sources, rules)
    rows = []
    for stage in (0, 1):
        prefix = events[:stage+2]
        pin = prefix[-1]['event_hash']
        isolated = study.repair.RepairBook.replay(prefix, receipt.distinct, mode='full')
        full = derived.CountProjection(isolated, unit, sources, rules)
        values, _ = view.read(through_hash=pin)
        total = values['sum']
        facts = [e.state for e in total.evidence]
        if (values != full.read(through_hash=pin)[0] or total.quantity != totals[stage]
                or [s.quantity for s in facts] != [revised if stage else first, second]
                or [s.report for s in facts] != ['丙' if stage else '甲', '乙']):
            raise ValueError('Receipt or independent target mismatch')
        for kind in QUESTIONS:
            single = kind == 'single'
            when = DAYS[0] if single else '和'.join(DAYS)+'两天合计'
            question = f'根据已收到的消息，{when}{person}{activity}有多少{unit}？'
            for mode in MODES:
                text = evidence(prefix, unit, mode)+'\n'+question
                rows.append(dict(stage=stage, kind=kind, mode=mode, text=text, receipt=pin,
                                 sources=[s.report for s in (facts[:1] if single else facts)],
                                 expected=facts[0].quantity if single else total.quantity))
    return rows


def prepare(tok, histories):
    rows, batches = [], []
    for case, events in zip(CASES, histories, strict=True):
        group = plans(case, events)
        prompts = list(receipt.prompts(tok, [{'question': r['text']} for r in group], True))
        for row, prompt in zip(group, prompts, strict=True):
            row['prompt'] = study.sha(prompt)
        rows.append(group)
        batches.append(prompts)
    if len({r['prompt'] for group in rows for r in group}) != 32 or study.context.LIMIT != 512:
        raise ValueError('Unexpected cohort or decode budget')
    modules = (runner, runner.loader, study, derived, study.history.counts, study.repair,
               study.worlds, study.context, receipt, receipt.readout, audit)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules), ROOT/'spora/research_count_status.py',
             ROOT/'spora/generation_trace.py', ROOT/'spora/chat_template_text.py']
    bound = dict(files={p.relative_to(ROOT).as_posix(): audit.sha(p) for p in paths}, model=audit.WEIGHT_SHA,
                 synthetic=True, publishable=False, native=True, budget=512, batch=8, inputs=study.sha(batches),
                 scoring='conclusion, supported basis, obsolete final value, incomplete, strict across both receipts')
    return dict(bindings=bound, histories=histories, rows=rows), batches


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--generate', metavar='PLAN_SHA256')
    action.add_argument('--verify', metavar='RESULT_SHA256')
    cli.add_argument('--answers', action='store_true')
    args = cli.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    plan, result = args.root/'plan.json', args.root/'result.json'
    if args.prepare:
        source, _ = prepare(tok, [build(case) for case in CASES])
        args.root.mkdir(exist_ok=False)
        study.save(plan, source)
        print('Plan', audit.sha(plan))
        return
    if args.verify:
        obj = audit.pinned_json(result, args.verify)
    pin = args.generate or obj['protocol']['plan']
    source = audit.pinned_json(plan, pin)
    expected, batches = prepare(tok, source['histories'])
    protocol = runner.manifest(pin)
    if source != expected or (args.verify and obj['protocol'] != protocol):
        raise ValueError('Changed source or protocol')
    reference, old = runner.reference(tok)
    if args.generate:
        if any(args.root.glob('output-*.json')) or result.exists():
            raise FileExistsError('Use a fresh experiment directory')
        model = runner.load_model()
    files, summaries = {}, {}
    for i, batch in enumerate([reference, *batches]):
        path = args.root/f'output-{i}.json'
        output = audit.pinned_json(path, obj['files'][path.name]) if args.verify else runner.decode(model, tok, batch)
        summaries[path.name] = study.verify_batch(tok, batch, output)
        if not i and output['sequences'] != old:
            raise ValueError('Reference mismatch')
        if args.generate:
            study.save(path, output)
        files[path.name] = audit.sha(path)
        print(path.name, files[path.name], 'truncated', sum(not s['ended'] for s in summaries[path.name]), flush=True)
        if args.answers and i:
            for j, seq in enumerate(output['sequences']):
                parsed = receipt.split_output(tok, seq, True)
                print(i, j, parsed['ended'], parsed['status'], ' '.join(parsed['answer'].split()))
    if args.verify:
        if obj['summary'] != summaries or obj['files'] != files:
            raise ValueError('Changed results')
        print('Verified isolated receipts, model inputs, reference and stored sequence boundaries.')
    else:
        audit.check_files()
        if audit.sha(plan) != pin or prepare(tok, source['histories'])[0] != source:
            raise ValueError('Changed plan or sources')
        study.save(result, dict(protocol=protocol, files=files, summary=summaries,
                               seconds=time.perf_counter()-started, peak=torch.cuda.max_memory_allocated()))
        print('Result', audit.sha(result))


if __name__ == '__main__':
    main()
