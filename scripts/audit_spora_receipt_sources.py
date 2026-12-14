"""Bind paired single-question model inputs to exact synthetic historical views."""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_count_receipts as history
from spora import research_bitemporal_repair as repair

worlds, receipt, audit = history.worlds, history.receipt, history.audit
context, torch = worlds.context, worlds.torch
save = receipt.readout.short.save
ARMS = ('raw', 'label', 'select', 'hypothesis')
# Second pair is hypothetical only. It is never submitted to the book.
CASES = (
    ('地砖', '块', '型号', (9, 5), 'total', ((3, 4), (2, 6)), 0),
    ('海报', '张', '', (8, 3), 'gap', ((2, 6), (7, 4)), 0),
    ('纽扣', '枚', '', (3, 6), 'total', ((5, 2), (1, 3)), 0),
    ('折扇', '把', '款号', (4, 9), 'gap', ((8, 2), (1, 4)), 0),
)


def sha(value):
    return audit.digest(audit.canonical(value).encode('utf-8'))


def render(book, pin, item, unit, field, task, hypothetical, arm):
    if arm not in ARMS or task not in ('lookup', 'total', 'gap'):
        raise ValueError('Unknown condition')
    parts, sources = [], []
    lookup = task == 'lookup'
    if arm != 'select' or lookup:
        cells = [book.observation(item, field or '无名栏', on=d, through_hash=pin) for d in history.DAYS]
        if any(r is None or r.signal == 'uncertain' for r in cells):
            raise ValueError('Missing sheet evidence')
        sources.extend(r.event for r in cells)
        column = field or '没有标题和单位的一栏'
        prefix = '' if arm == 'raw' else '【领用单】'
        parts.append(f'{prefix}{item}的{column}昨天写着{cells[0].value}，今天写着{cells[1].value}。')
    if arm != 'select' or not lookup:
        readings = history.counts.daily_counts(book, item, unit, history.DAYS, through_hash=pin)
        facts = []
        for day, row in zip(receipt.WHEN, readings, strict=True):
            if row is not None:
                facts.append(f'{day}领走{row.quantity}{unit}{item}')
                sources.append(row.event)
        if facts:
            parts.append(('' if arm == 'raw' else '【实物清点】')+'，'.join(facts)+'。')
    if arm == 'hypothesis':
        x, y = hypothetical
        parts.append(f'【假设，非记录】昨天领走{x}{unit}{item}，今天领走{y}{unit}{item}。')
    question = {'total': f'昨天和今天共领走几{unit}{item}？',
                'gap': f'昨天和今天领走的{item}数量相差几{unit}？',
                'lookup': f'今天{item}的{field or "无标题栏"}里写的数字是什么？'}[task]
    return dict(receipt=pin, sources=sources, text=''.join(parts)+question,
                hypothetical=list(hypothetical) if arm == 'hypothesis' else None)


def plans(histories):
    rows = {arm: [] for arm in ARMS}
    for i, (case, events) in enumerate(zip(CASES, histories, strict=True)):
        history.evaluate(case, events)
        item, unit, field, _, task, alternatives, _ = case
        book = repair.RepairBook.replay(events, receipt.distinct)
        for step, query in ((1, task), (3, task), (4 if i < 2 else 5, task), (3, 'lookup')):
            pin = events[step]['event_hash']
            for arm in ARMS:
                row = render(book, pin, item, unit, field, query, alternatives[1], arm)
                rows[arm].append(dict(row, stream=i, task=query))
    return rows


def prepare(tok, histories):
    rows = plans(histories)
    prompts = {arm: worlds.prior.prompts(tok, [r['text'] for r in group]) for arm, group in rows.items()}
    for arm, group in rows.items():
        for row, tokens in zip(group, prompts[arm], strict=True):
            row['prompt_sha256'] = sha(tokens)
    modules = (history, history.counts, repair, worlds, context, worlds.prior, receipt, receipt.readout, audit)
    sources = {Path(m.__file__).name: audit.sha(Path(m.__file__)) for m in modules}
    bound = dict(script=audit.sha(Path(__file__)), sources=sources, model=audit.WEIGHT_SHA,
                 limit=context.LIMIT, synthetic=True, publishable=False, native=True,
                 histories=sha(histories), plan=sha(rows), batch=8)
    return bound, rows, prompts


def batch_view(tok, ids, mask, prompts):
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    expected, valid = receipt.readout.batch(prompts, pad, 'cpu')
    if not torch.equal(ids.cpu(), expected) or not torch.equal(mask.cpu(), valid):
        raise ValueError('Unexpected first model input')
    return sha([ids.tolist(), mask.tolist()])


def generate(model, tok, prompts):
    captured = []

    def observe(_model, args, kwargs):
        if not captured:
            captured.append(batch_view(tok, kwargs['input_ids'], kwargs['attention_mask'], prompts))

    handle = model.register_forward_pre_hook(observe, with_kwargs=True)
    try:
        sequences = context.generate(model, tok, prompts, None, [context.scope.OFF]*len(prompts))
    finally:
        handle.remove()
    if len(captured) != 1:
        raise ValueError('No prefill observation')
    return dict(prefill=captured[0], sequences=sequences)


def verify_batch(tok, prompts, output):
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids, mask = receipt.readout.batch(prompts, pad, 'cpu')
    if len(prompts) != 8 or output['prefill'] != sha([ids.tolist(), mask.tolist()]):
        raise ValueError('Changed model input')
    return worlds.inspect(tok, output['sequences'])


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    commands = cli.add_mutually_exclusive_group(required=True)
    commands.add_argument('--prepare', action='store_true')
    commands.add_argument('--generate', metavar='PLAN_SHA256')
    commands.add_argument('--verify', metavar='RESULT_SHA256')
    cli.add_argument('--answers', action='store_true')
    args = cli.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    plan, result = args.root/'plan.json', args.root/'result.json'
    if args.prepare:
        histories = [history.fixture(case) for case in CASES]
        bound, rows, _ = prepare(tok, histories)
        args.root.mkdir(exist_ok=False)
        save(plan, dict(bindings=bound, histories=histories, rows=rows))
        print('Plan', audit.sha(plan))
        return
    if args.verify:
        obj = audit.pinned_json(result, args.verify)
    pin = args.generate or obj['plan']
    source = audit.pinned_json(plan, pin)
    bound, rows, inputs = prepare(tok, source['histories'])
    if source['bindings'] != bound or source['rows'] != rows:
        raise ValueError('Plan drift')
    if args.generate:
        if result.exists() or any(args.root.glob('batch-*.json')):
            raise FileExistsError('Use a fresh experiment directory')
        audit.configure_cuda_reduction_precision()
        model = audit.transformers.AutoModelForCausalLM.from_pretrained(
            audit.MODEL, local_files_only=True, trust_remote_code=False, dtype=torch.float16,
            attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
    summaries, files = {}, {}
    for arm, prompts in inputs.items():
        for offset in (0, 8):
            name = f'batch-{arm}-{offset}.json'
            path = args.root/name
            batch = prompts[offset:offset+8]
            print(name, flush=True)
            if args.verify:
                output = audit.pinned_json(path, obj['files'][name])
            else:
                output = generate(model, tok, batch)
                save(path, output)
            files[name] = audit.sha(path)
            summaries[name] = verify_batch(tok, batch, output)
            if args.answers:
                for i, seq in enumerate(output['sequences'], offset):
                    parsed = receipt.split_output(tok, seq, True)
                    print(i, parsed['ended'], parsed['status'], ' '.join(parsed['answer'].split()))
    if args.verify:
        if obj['summary'] != summaries or obj['files'] != files:
            raise ValueError('Changed recorded generation')
        print('Verified receipt views, prompt hashes, observed prefill batches and stored sequences.')
    else:
        audit.check_files()
        if audit.sha(plan) != pin or prepare(tok, source['histories'])[0] != bound:
            raise ValueError('Source changed during generation')
        save(result, dict(plan=pin, files=files, summary=summaries, seconds=time.perf_counter()-start,
                          peak=torch.cuda.max_memory_allocated()))
        print('Result', audit.sha(result))


if __name__ == '__main__':
    main()
