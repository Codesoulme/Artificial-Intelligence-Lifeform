"""One held-out replication with shared prefixes and matched post-correction views."""
import argparse
from pathlib import Path
import time

from scripts import audit_spora_date_roles as parent

prior, base, runner, study, audit = parent.prior, parent.base, parent.runner, parent.study, parent.audit
CASES = (
    ('小棠', '裁好的书签', '枚', 14, 7, 23, (21, 30)),
    ('小博', '装订的讲义', '本', 28, 6, 15, (34, 21)),
    ('小茗', '包装的礼盒', '个', 16, 8, 27, (24, 35)),
    ('小卓', '洗好的照片', '张', 25, 13, 9, (38, 22)),
)


def groups(histories):
    rows = {'before': [], 'after-a': [], 'after-b': []}
    for i, (case, events) in enumerate(zip(CASES, histories, strict=True)):
        for row in prior.conditions(case, events, i+12):
            name = ('after-a' if i < 2 else 'after-b') if row['stage'] else 'before'
            rows[name].append(row)
    return rows


def prepare(tok, histories):
    _, reference, expected, _ = parent.baseline(tok)
    rows = groups(histories)
    inputs = {'reference': reference}
    for name, group in rows.items():
        inputs[name] = list(base.receipt.prompts(tok, [{'question': r['text']} for r in group], True))
        for row, prompt in zip(group, inputs[name], strict=True):
            row['prompt'] = study.sha(prompt)
    if len({r['prompt'] for group in rows.values() for r in group}) != 24 or any(
            len(batch) != 8 for batch in inputs.values()):
        raise ValueError('Unexpected cohort')
    plan = dict(script=audit.sha(Path(__file__)), parent=parent.PIN, model=audit.WEIGHT_SHA,
                histories=histories, rows=rows, inputs=study.sha(inputs), synthetic=True,
                publishable=False, budget=512, review='complete visible body only; unique boxed integer '
                'or unresolved; report source, fact date, operands, operation and basis separately; '
                'strict requires all and correct conclusion; compare paired views and both receipts; no retries')
    return plan, inputs, expected


@base.torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--generate')
    action.add_argument('--verify')
    args = cli.parse_args()
    start = time.perf_counter()
    base.torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    plan, result = args.root/'plan.json', args.root/'result.json'
    if args.prepare:
        source = prepare(tok, [base.build(c) for c in CASES])[0]
        args.root.mkdir(exist_ok=False)
        study.save(plan, source)
        print('Plan', audit.sha(plan))
        return
    saved = audit.pinned_json(result, args.verify) if args.verify else None
    pin = args.generate or saved['protocol']['plan']
    source = audit.pinned_json(plan, pin)
    expected, inputs, reference = prepare(tok, source['histories'])
    protocol = runner.manifest(pin)
    if expected != source or (args.verify and saved['protocol'] != protocol):
        raise ValueError('Protocol mismatch')
    if args.generate:
        if set(args.root.iterdir()) != {plan}:
            raise FileExistsError('Fresh plan required')
        model = runner.load_model()
    files, summary = {}, {}
    for name, batch in inputs.items():
        path = args.root/(name+'.json')
        data = audit.pinned_json(path, saved['files'][name]) if args.verify else runner.decode(model, tok, batch)
        summary[name] = study.verify_batch(tok, batch, data)
        if name == 'reference' and data != reference:
            raise ValueError('Frozen reference mismatch')
        if args.generate:
            study.save(path, data)
        files[name] = audit.sha(path)
        print(name, files[name], flush=True)
    if args.verify:
        if files != saved['files'] or summary != saved['summary']:
            raise ValueError('Changed outputs')
        print('Verified')
        return
    audit.check_files()
    if audit.sha(plan) != pin or prepare(tok, source['histories'])[0] != source:
        raise ValueError('Changed sources')
    study.save(result, dict(protocol=protocol, files=files, summary=summary,
                            seconds=time.perf_counter()-start, peak=base.torch.cuda.max_memory_allocated()))
    print('Result', audit.sha(result))


if __name__ == '__main__':
    main()
