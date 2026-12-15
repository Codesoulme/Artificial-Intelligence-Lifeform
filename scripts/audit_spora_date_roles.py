"""Frozen paired date-role readout. Reuse checked development baselines only."""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_effective_evidence as prior

base, study, runner, audit = prior.base, prior.study, prior.runner, prior.audit
PARENT = ROOT/'runs/research/spora-effective-evidence-v1-20261215'
PIN = '04de09d8b176cbd7af51c17981d7178d7c6685a057de825423ada1ea67f37aa4'
HOLDOUT = (
    ('小宁', '绘制的海报', '张', 17, 6, 24, (23, 30)),
    ('小闻', '修好的台灯', '盏', 21, 9, 8, (30, 17)),
    ('小薇', '编好的花篮', '只', 7, 16, 13, (23, 29)),
    ('小田', '刻好的印章', '枚', 26, 18, 5, (44, 23)),
)


def paired(case, events, index):
    rows = []
    for row in prior.conditions(case, events, index):
        if row['mode'] == 'history':
            continue
        a, b, question = row['text'].splitlines()
        labeled = []
        for line in (a, b):
            observed, rest = line.split('收到消息，')
            if observed not in (*base.DAYS, base.LATE) or rest[:10] not in base.DAYS:
                raise ValueError('Unknown date')
            labeled.append(f'收信日：{observed}收到消息，事实日：{rest}')
        rows.append(dict(row, mode='plain'))
        rows.append(dict(row, mode='roles', text='\n'.join([*labeled, question])))
    return rows


def baseline(tok):
    result = audit.pinned_json(PARENT/'result.json', PIN)
    pin = result['protocol']['plan']
    plan = audit.pinned_json(PARENT/'plan.json', pin)
    expected, inputs, reference = prior.prepare(tok, plan['histories'])
    if expected != plan or runner.manifest(pin) != result['protocol']:
        raise ValueError('Parent protocol changed')
    reused = {}
    for name in prior.NAMES:
        data = audit.pinned_json(PARENT/(name+'.json'), result['files'][name])
        if study.verify_batch(tok, inputs[name], data) != result['summary'][name]:
            raise ValueError('Parent summary mismatch')
        if name == 'reference':
            if data != reference:
                raise ValueError('Parent reference mismatch')
            continue
        for row, seq in zip(plan['rows'][name], data['sequences'], strict=True):
            if row['case'] >= 4 and row['mode'] != 'history':
                reused[row['prompt']] = (dict(row, mode='plain'), seq)
    return plan['histories'], inputs['reference'], reference, reused


def prepare(tok, histories):
    development, ref_inputs, reference, reused = baseline(tok)
    rows, inputs, archived = {}, {'reference': ref_inputs}, {}
    for i, (case, events) in enumerate(zip(prior.NEW+HOLDOUT, development+histories, strict=True), 4):
        for row in paired(case, events, i):
            request = dict(question=row['text'], mode='off', budget=512, reset=True, record_experience=False)
            prompt = audit.reconstruct(request, [], tok, None)['prompt']
            key = row['prompt'] = study.sha(prompt)
            split = 'dev' if i < 8 else 'test'
            name = f"{split}-{row['stage']}-{row['mode']}"
            rows.setdefault(name, []).append(row)
            if split == 'dev' and row['mode'] == 'plain':
                old, archived[key] = reused.pop(key)
                if old != row:
                    raise ValueError('Unmatched parent receipt')
            else:
                inputs.setdefault(name, []).append(prompt)
    if (reused or len(rows) != 8 or len(inputs) != 7 or any(len(b) != 8 for b in inputs.values())
            or len({r['prompt'] for g in rows.values() for r in g}) != 64):
        raise ValueError('Wrong cohort')
    plan = dict(script=audit.sha(Path(__file__)), parent=PIN, histories=histories, rows=rows,
                inputs=study.sha(inputs), synthetic=True, publishable=False, budget=512,
                review='final number; explicit date binding; operands; operation; grounded basis; '
                       'truncation; strict before-after pairs by split, view and question')
    return plan, inputs, reference, archived


@base.torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    actions = cli.add_mutually_exclusive_group(required=True)
    actions.add_argument('--prepare', action='store_true')
    actions.add_argument('--generate')
    actions.add_argument('--verify')
    args = cli.parse_args()
    start = time.perf_counter()
    base.torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    plan, result = args.root/'plan.json', args.root/'result.json'
    if args.prepare:
        source = prepare(tok, [base.build(c) for c in HOLDOUT])[0]
        args.root.mkdir(exist_ok=False)
        study.save(plan, source)
        print('Plan', audit.sha(plan))
        return
    saved = audit.pinned_json(result, args.verify) if args.verify else None
    pin = args.generate or saved['protocol']['plan']
    source = audit.pinned_json(plan, pin)
    expected, inputs, reference, archived = prepare(tok, source['histories'])
    protocol = runner.manifest(pin)
    if source != expected or (saved and saved['protocol'] != protocol):
        raise ValueError('Changed plan or protocol')
    if args.generate:
        if set(args.root.iterdir()) != {plan}:
            raise FileExistsError('Fresh plan directory required')
        model = runner.load_model()
    files, summaries, sequences = {}, {}, {}
    for name, batch in inputs.items():
        path = args.root/(name+'.json')
        data = (audit.pinned_json(path, saved['files'][name]) if args.verify
                else runner.decode(model, tok, batch))
        summaries[name] = study.verify_batch(tok, batch, data)
        if name == 'reference' and data != reference:
            raise ValueError('Reference mismatch')
        if args.generate:
            study.save(path, data)
        files[name] = audit.sha(path)
        sequences[name] = data['sequences']
        print(name, files[name], flush=True)
    if args.verify:
        if files != saved['files'] or summaries != saved['summary']:
            raise ValueError('Changed output or summary')
        for name, group in sorted(source['rows'].items()):
            batch = sequences.get(name) or [archived[r['prompt']] for r in group]
            for row, seq in zip(group, batch, strict=True):
                parsed = base.receipt.split_output(tok, seq, True)
                print(name, row['case'], row['kind'], row['expected'], parsed['ended'],
                      parsed['status'], ' '.join(parsed['answer'].split()))
        print('Verified')
        return
    audit.check_files()
    if audit.sha(plan) != pin or prepare(tok, source['histories'])[0] != source:
        raise ValueError('Changed sources')
    study.save(result, dict(protocol=protocol, files=files, summary=summaries,
                           seconds=time.perf_counter()-start, peak=base.torch.cuda.max_memory_allocated()))
    print('Result', audit.sha(result))


if __name__ == '__main__':
    main()
