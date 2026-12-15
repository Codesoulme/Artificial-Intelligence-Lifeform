"""Paired frozen readouts with and without superseded daily reports."""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_temporal_natural_readout_20261215 as base

study, runner, audit = base.study, base.runner, base.audit
OLD = ROOT/'runs/research/spora-temporal-natural-readout-v1-20261215'
RESULT = 'd81fdd1cbce5afb91a8269c7b7581583df5c9be7007e0078f6d6622587e42414'
NEW = (
    ('小妙', '折好的纸星', '颗', 12, 4, 18, (16, 22)),
    ('小林', '印好的画册', '本', 25, 8, 11, (33, 19)),
    ('小乔', '缝好的布袋', '只', 9, 14, 17, (23, 31)),
    ('小余', '录制的短片', '段', 18, 21, 6, (39, 27)),
)
NAMES = ('reference', 'regression', 'before', 'after-a', 'after-b')


def effective_events(book, case, pin):
    person, activity, unit = case[:3]
    readings = study.history.counts.daily_counts(book, person+activity, unit, base.DAYS,
                                                 through_hash=pin)
    if any(r is None for r in readings):
        raise ValueError('Incomplete daily evidence')
    keep = {r.event for r in readings}
    selected = []
    for event in book.ledger.ledger_events:
        if event['event_id'] in keep:
            selected.append(event)
        if event['event_hash'] == pin:
            break
    if len(selected) != 2:
        raise ValueError('Unresolved reports')
    return selected


def conditions(case, events, index):
    book = study.repair.RepairBook.replay(events, base.receipt.distinct)
    rows = []
    for row in base.plans(case, events):
        if row['mode'] != 'raw':
            continue
        pin = row['receipt']
        active = effective_events(book, case, pin)
        visible = events[:2+row['stage']]
        if active != (visible[1:] if row['stage'] else visible):
            raise ValueError('Selection disagrees with hand-checked prefix')
        question = row['text'].splitlines()[-1]
        # Before the correction both inputs are identical. Generate once.
        arms = [('history', visible), ('active', active)] if row['stage'] else [('shared', visible)]
        for mode, subset in arms:
            text = base.evidence(subset, case[2], 'raw')+'\n'+question
            rows.append(dict(row, case=index, mode=mode, text=text,
                             visible=[e['event_id'] for e in subset]))
    return rows


def prepare(tok, histories):
    prior = audit.pinned_json(OLD/'result.json', RESULT)
    pin = prior['protocol']['plan']
    old = audit.pinned_json(OLD/'plan.json', pin)
    bound, batches = base.prepare(tok, old['histories'])
    if bound != old or prior['protocol'] != runner.manifest(pin):
        raise ValueError('Old protocol changed')
    reference = None
    for i, batch in enumerate(batches, 1):
        key = f'output-{i}.json'
        output = audit.pinned_json(OLD/key, prior['files'][key])
        if study.verify_batch(tok, batch, output) != prior['summary'][key]:
            raise ValueError('Invalid prior results')
        if i == 1:
            reference = output
    groups = [conditions(case, events, i) for i, (case, events) in
              enumerate(zip(base.CASES+NEW, old['histories']+histories, strict=True))]
    rows = {'regression': [r for g in groups[:4] for r in g if r['mode'] == 'active'],
            'before': [r for g in groups[4:] for r in g if not r['stage']],
            'after-a': [r for g in groups[4:6] for r in g if r['stage']],
            'after-b': [r for g in groups[6:] for r in g if r['stage']]}
    inputs = {'reference': batches[0]}
    for name, group in rows.items():
        inputs[name] = []
        for row in group:
            request = dict(question=row['text'], mode='off', budget=512, reset=True, record_experience=False)
            prompt = audit.reconstruct(request, [], tok, None)['prompt']
            row['prompt'] = study.sha(prompt)
            inputs[name].append(prompt)
    if any(len(b) != 8 for b in inputs.values()) or len({r['prompt'] for g in rows.values() for r in g}) != 32:
        raise ValueError('Unexpected prompt cohort')
    plan = dict(script=audit.sha(Path(__file__)), parent=RESULT, rows=rows, histories=histories,
                inputs=study.sha(inputs), synthetic=True, publishable=False, budget=512,
                review='final number, explicit grounded basis, obsolete final, operands, operation, truncation')
    return plan, inputs, reference


@base.torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--generate')
    action.add_argument('--verify')
    args = cli.parse_args()
    started = time.perf_counter()
    base.torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    plan, result = args.root/'plan.json', args.root/'result.json'
    if args.prepare:
        source, _, _ = prepare(tok, [base.build(c) for c in NEW])
        args.root.mkdir(exist_ok=False)
        study.save(plan, source)
        print('Plan', audit.sha(plan))
        return
    saved = audit.pinned_json(result, args.verify) if args.verify else None
    pin = args.generate or saved['protocol']['plan']
    source = audit.pinned_json(plan, pin)
    expected, inputs, reference = prepare(tok, source['histories'])
    protocol = runner.manifest(pin)
    if source != expected or (saved and saved['protocol'] != protocol):
        raise ValueError('Changed plan or protocol')
    if args.generate:
        if set(args.root.iterdir()) != {plan}:
            raise FileExistsError('Fresh plan directory required')
        model = runner.load_model()
    files, summaries = {}, {}
    for name in NAMES:
        path = args.root/(name+'.json')
        batch = inputs[name]
        output = (audit.pinned_json(path, saved['files'][name]) if args.verify
                  else runner.decode(model, tok, batch))
        summaries[name] = study.verify_batch(tok, batch, output)
        if name == 'reference' and output != reference:
            raise ValueError('Prior reference changed')
        if args.generate:
            study.save(path, output)
        files[name] = audit.sha(path)
        print(name, files[name], flush=True)
        if args.verify and name != 'reference':
            for row, seq in zip(source['rows'][name], output['sequences'], strict=True):
                parsed = base.receipt.split_output(tok, seq, True)
                print(row['case'], row['kind'], row['mode'], row['expected'], parsed['ended'],
                      ' '.join(parsed['answer'].split()))
    if args.verify:
        if saved['files'] != files or saved['summary'] != summaries:
            raise ValueError('Invalid summaries or output files')
        print('Verified')
    else:
        audit.check_files()
        if audit.sha(plan) != pin or prepare(tok, source['histories'])[0] != source:
            raise ValueError('Source changed')
        study.save(result, dict(protocol=protocol, files=files, summary=summaries,
                               seconds=time.perf_counter()-started, peak=base.torch.cuda.max_memory_allocated()))
        print('Result', audit.sha(result))


if __name__ == '__main__':
    main()
