"""Matched receipt experiment: omitted, never observed, zero, equal, corrected, withdrawn."""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_spora_receipt_streamed as runner
from spora import research_count_status as status

study, audit, torch = runner.study, runner.audit, runner.torch
receipt = study.receipt
DAYS = receipt.DAYS
WIDTH = 64
CASES = (('卡套', '个', 'total'), ('书签', '张', 'gap'))
STREAMS = [(item, unit, task, fixed) for item, unit, task in CASES for fixed in (0, 1)]
# Each batch shares one history. The same missing-side question is repeated after withdrawal.
ROWS = (('known', False), ('known', True), ('zero', False), ('same', False),
        ('change', False), ('undo', False), ('undo', True), ('lookup', False))


def build(spec):
    item, unit, _, fixed = spec
    book = study.repair.RepairBook(receipt.distinct)
    key = status.count_field(unit)

    def submit(name, field, day, value):
        book.submit(name, item, field, DAYS[1], action='report', source='user_statement',
                    effective=DAYS[day], value=str(value))

    submit('sheet', '批号', 1, 9)
    submit('known', key, fixed, 6)
    for name, value in (('zero', 0), ('same', 6), ('change', 2)):
        submit(name, key, 1-fixed, value)
    book.submit('undo', item, key, DAYS[1], action='withdraw', source='user_undo', target='change')
    return book.ledger.ledger_events


def describe(book, spec, pin, explicit, lookup):
    item, unit, task, fixed = spec
    states = status.count_statuses(book, item, unit, DAYS, through_hash=pin)
    facts = []
    for day, state in zip(receipt.WHEN, states, strict=True):
        if state.status == 'observed':
            facts.append(f'{day}发放了{state.quantity}{unit}{item}。')
        elif explicit:
            description = {'unseen': '尚未收到', 'withdrawn': '已撤回', 'pending': '待确认'}[state.status]
            facts.append(f'{day}的发放数量记录{description}。')
    if lookup:
        code = book.observation(item, '批号', on=DAYS[1], through_hash=pin)
        if not code or not code.admitted:
            raise ValueError('Missing lot number')
        facts.append(f'今天发放的{item}批号是{code.value}。')
        question = f'今天发放的{item}批号是什么？'
    elif task == 'total':
        question = f'这两天一共发放了多少{unit}{item}？'
    else:
        question = f'这两天发放的{item}数量相差多少{unit}？'
    return dict(receipt=pin, states=[asdict(state) for state in states], explicit=explicit,
                sheet=code.event if lookup else None, text=''.join(facts)+question)


def plans(spec, events):
    if [(e['event_id'], e['payload']) for e in events] != [(e['event_id'], e['payload']) for e in build(spec)]:
        raise ValueError('Changed history')
    book = study.repair.RepairBook.replay(events, receipt.distinct)
    positions = {e['event_id']: i for i, e in enumerate(events)}
    rows = []
    for name, explicit in ROWS:
        pos = positions['undo' if name == 'lookup' else name]
        args = spec, events[pos]['event_hash'], explicit, name == 'lookup'
        row = describe(book, *args)
        prefix = study.repair.RepairBook.replay(events[:pos+1], receipt.distinct, mode='full')
        if describe(prefix, *args) != row:
            raise ValueError('Future event affected a historical input')
        rows.append(row)
    if rows[0]['text'] != rows[5]['text'] or rows[1]['text'] == rows[6]['text']:
        raise ValueError('Unmatched absence controls')
    return rows


def fixed_input(tok, prompts):
    if len(prompts) != 8 or any(not 0 < len(row) <= WIDTH for row in prompts):
        raise ValueError('Invalid fixed-width batch')
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    values = [[pad]*(WIDTH-len(row))+row for row in prompts]
    mask = [[0]*(WIDTH-len(row))+[1]*len(row) for row in prompts]
    return values, mask


def prepare(tok, histories):
    rows, batches = [], []
    for spec, events in zip(STREAMS, histories, strict=True):
        group = plans(spec, events)
        prompts = study.worlds.prior.prompts(tok, [r['text'] for r in group])
        values, mask = fixed_input(tok, prompts)
        for row, tokens in zip(group, prompts, strict=True):
            row['prompt'] = study.sha(tokens)
        rows.append(group)
        batches.append((values, mask))
    modules = (runner, runner.loader, study, status, study.history.counts, study.repair,
               study.worlds, study.worlds.prior, study.context, receipt, receipt.readout, audit)
    binding = dict(script=audit.sha(Path(__file__)), sources={Path(m.__file__).name: audit.sha(Path(m.__file__))
                   for m in modules}, model=audit.WEIGHT_SHA, limit=study.context.LIMIT, width=WIDTH,
                   synthetic=True, publishable=False, histories=study.sha(histories), inputs=study.sha(batches))
    return dict(bindings=binding, rows=rows, histories=histories), batches


def generate(model, tok, batch):
    ids, mask = (torch.tensor(x, device=model.device) for x in batch)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    observations = []

    def observe(_model, _args, kwargs):
        if not observations:
            actual = study.sha([kwargs['input_ids'].tolist(), kwargs['attention_mask'].tolist()])
            if actual != study.sha(batch):
                raise ValueError('Actual input differs from plan')
            observations.append(actual)

    hook = model.register_forward_pre_hook(observe, with_kwargs=True)
    try:
        output = model.generate(input_ids=ids, attention_mask=mask, pad_token_id=pad,
                                eos_token_id=tok.eos_token_id, max_new_tokens=study.context.LIMIT,
                                do_sample=False, num_beams=1, repetition_penalty=1.)
    finally:
        hook.remove()
    if not observations or not torch.equal(output[:, :WIDTH], ids):
        raise ValueError('No verified prefill')
    sequences = []
    for seq in output[:, WIDTH:].tolist():
        if tok.eos_token_id in seq:
            stop = seq.index(tok.eos_token_id)+1
            if any(t != pad for t in seq[stop:]):
                raise ValueError('Unexpected padding')
            seq = seq[:stop]
        sequences.append(seq)
    return dict(prefill=observations[0], sequences=sequences)


def inspect(tok, batch, output):
    if output['prefill'] != study.sha(batch):
        raise ValueError('Wrong input')
    summary = study.worlds.inspect(tok, output['sequences'])
    if output['sequences'][0] != output['sequences'][5]:
        raise ValueError('Identical omitted prompts produced different sequences')
    return summary


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--generate', metavar='PLAN_SHA256')
    mode.add_argument('--verify', metavar='RESULT_SHA256')
    cli.add_argument('--answers', action='store_true')
    args = cli.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    plan, result = args.root/'plan.json', args.root/'result.json'
    if args.prepare:
        source, _ = prepare(tok, [build(spec) for spec in STREAMS])
        args.root.mkdir(exist_ok=False)
        study.save(plan, source)
        print(audit.sha(plan))
        return
    if args.verify:
        obj = audit.pinned_json(result, args.verify)
    pin = args.generate or obj['protocol']['plan']
    source = audit.pinned_json(plan, pin)
    expected, batches = prepare(tok, source['histories'])
    protocol = runner.manifest(pin)
    if source != expected or (args.verify and obj['protocol'] != protocol):
        raise ValueError('Changed protocol')
    reference, old = runner.reference(tok)
    if args.generate:
        if any(args.root.glob('output-*.json')) or result.exists():
            raise FileExistsError('Use a new experiment directory')
        model = runner.load_model()
    files, summaries = {}, {}
    for i, batch in enumerate([reference, *batches]):
        path = args.root/f'output-{i}.json'
        if args.verify:
            output = audit.pinned_json(path, obj['files'][path.name])
        else:
            torch.cuda.empty_cache()
            output = runner.decode(model, tok, batch) if not i else generate(model, tok, batch)
        if i == 0:
            summary = study.verify_batch(tok, batch, output)
            if output['sequences'] != old:
                raise ValueError('Reference mismatch')
        else:
            summary = inspect(tok, batch, output)
        if args.generate:
            study.save(path, output)
        files[path.name] = audit.sha(path)
        summaries[path.name] = summary
        print(path.name, files[path.name], 'truncated', [j for j, r in enumerate(summary) if not r['ended']], flush=True)
        if args.answers and i:
            for j, seq in enumerate(output['sequences']):
                parsed = receipt.split_output(tok, seq, True)
                print(j, parsed['ended'], parsed['status'], ' '.join(parsed['answer'].split()))
    if args.verify:
        if obj['summary'] != summaries or obj['files'] != files:
            raise ValueError('Result mismatch')
        print('Verified all receipt prefixes, batches, prior reference, boundaries and omitted controls.')
    else:
        audit.check_files()
        if audit.sha(plan) != pin or prepare(tok, source['histories'])[0] != source:
            raise ValueError('Changed inputs')
        study.save(result, dict(protocol=protocol, files=files, summary=summaries,
                                seconds=time.perf_counter()-started, peak=torch.cuda.max_memory_allocated()))
        print(audit.sha(result))


if __name__ == '__main__':
    main()
