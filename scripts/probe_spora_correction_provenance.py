"""Compare current answers with and without a receipt-derived status line."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

from scripts import probe_spora_correction_answers as prior
from spora import research_correction_provenance as provenance

audit, base, runner = prior.source, prior.base, prior.runner
sha, save, pinned = prior.sha, prior.save, audit.pinned
PAIRS = (('程璐','宋航'), ('冯悦','高哲'))
JOBS = ('布景','清点')
NOTES = {
    'no_assignment': '从未登记过更正',
    'withdrawn': '登记的更正已被撤回',
    'revision_mismatch': '更正引用的名单已换版，原序号失效',
    'direct': '直接按姓名登记的更正仍然有效',
}


def specifications():
    for pair, job, rev in product(PAIRS, JOBS, range(2)):
        names = list(pair[::1-2*rev])
        record = job+'由'+pair[JOBS.index(job)]+'负责'
        for status, index, slot in [('no_assignment',2,0), ('withdrawn',4,0),
                                    ('revision_mismatch',6,0), ('direct',6,0), ('direct',6,1)]:
            original = names[::-1] if index == 6 else names
            gold = 'name'+str(1-slot) if status == 'direct' else 'pos0'
            yield dict(names=original, task=job, record=record, gold=gold), index, names, status, slot


def histories():
    return [audit.build(row).ledger.ledger_events[:i+1] for row,i,*_ in specifications()]


def material(events):
    prompts, rows = {}, []
    for spec, log in zip(specifications(), events, strict=True):
        row, i, names, status, slot = spec
        if len(log) != i+1:
            raise ValueError('Unexpected history length')
        book = audit.RepairBook.replay(log, audit.change)
        pin = log[-1]['event_hash']
        job = row['task']
        def lookup(field):
            return book.observation('stage',field,on=audit.DAY,through_hash=pin).value
        record = lookup(audit.review.source_field(job))
        proof = provenance.explain(book,'stage',job,audit.DAY,through_hash=pin)
        expected = names[slot] if status == 'direct' else None
        if (json.loads(lookup(audit.ROSTER)) != names or record != row['record'] or
                (proof.status,proof.person) != (status,expected)):
            raise ValueError('Unexpected receipt projection')
        target = proof.person or prior.EMPTY
        plain = prior.question(names, job, record, target)
        head, question = plain.split('问题：')
        enriched = head+'登记情况：'+NOTES[proof.status]+'。\n'
        views = [plain, enriched+'问题：'+question]
        if expected is None:
            why = '问题：确认单未能确定'+job+'负责人的原因是什么？\n答案：'
            views.extend([head+why, enriched+why])
        rows.append(dict(status=status, names=names, target=target, receipt=pin,
                         indices=[prompts.setdefault(x,len(prompts)) for x in views]))
    if len(prompts) != 96 or len(rows) != 40:
        raise ValueError('Unexpected prompt overlap')
    return list(prompts), rows


def grade(rows, answers):
    scores = Counter()
    seen = set()
    for row in rows:
        named = row['status'] == 'direct'
        exact = []
        for arm, idx in zip(('plain','status'),row['indices'][:2],strict=True):
            text, end = answers[idx]
            correct = end != 'truncated' and text.strip().removesuffix('。') == row['target']
            exact.append(correct)
            if idx in seen:
                continue
            seen.add(idx)
            key = arm+('_named' if named else '_missing')
            scores[key+'_total'] += 1
            scores[key+'_exact'] += correct
            scores[key+'_mentions'] += any(n in text for n in row['names'])
            scores[key+'_truncated'] += end == 'truncated'
        if named:
            scores['lost_named'] += exact == [True,False]
        else:
            scores[row['status']+'_exact'] += exact[1]
    # Keep the open-ended reasons for separate review; plain questions lack the cause.
    return dict(scores)


def plan(root, tok):
    prompts, rows = material(prior.read(root/'events.json'))
    inputs = [tok.encode(x,add_special_tokens=False) for x in prompts]
    if any(tok.decode(ids) != x for ids,x in zip(inputs,prompts,strict=True)):
        raise ValueError('Tokenization drift')
    files = [Path(__file__), *(Path(m.__file__) for m in (prior,provenance,audit,audit.review,
             base,runner,runner.loader)), *(runner.loader.MODEL/n for n in
             ('config.json','tokenizer.json','tokenizer_config.json'))]
    return dict(events=sha(root/'events.json'),rows=rows,inputs=inputs,files={p.name:sha(p) for p in files},
                model=runner.loader.WEIGHT_SHA,cap=runner.CAP,limit=base.LIMIT,synthetic=True,publishable=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--verify')
    args = cli.parse_args()
    root = args.root
    prior.torch.set_num_threads(2)
    tok = base.audit.transformers.AutoTokenizer.from_pretrained(runner.loader.MODEL,local_files_only=True)
    if args.run:
        root.mkdir(exist_ok=False)
        save(root/'events.json',histories())
        protocol = plan(root,tok)
        save(root/'plan.json',protocol)
    else:
        report = pinned(root/'result.json',args.verify)
        protocol = pinned(root/'plan.json',report['plan'])
        if protocol != plan(root,tok):
            raise ValueError('Protocol mismatch')
    weights = runner.loader.MODEL/'model.safetensors'
    if sha(weights) != protocol['model']:
        raise ValueError('Changed backbone')
    model = runner.load_model()
    inputs = protocol['inputs']
    outputs = [None]*len(inputs)
    for n,i in enumerate(range(len(inputs)) if args.run else reversed(range(len(inputs))),1):
        outputs[i] = base.generate(model,tok,inputs[i])
        if n % 24 == 0:
            print(n,'of',len(inputs),flush=True)
    peak = prior.torch.cuda.max_memory_allocated()
    if peak > runner.CAP or sha(weights) != protocol['model'] or plan(root,tok) != protocol:
        raise ValueError('Run integrity failure')
    answers = [base.first_sentence(tok,t) for t in outputs]
    scores = grade(protocol['rows'],answers)
    if args.run:
        save(root/'outputs.json',outputs)
        save(root/'result.json',dict(plan=sha(root/'plan.json'),outputs=sha(root/'outputs.json'),
                                     peak=peak,scores=scores))
    elif outputs != pinned(root/'outputs.json',report['outputs']) or scores != report['scores']:
        raise ValueError('Replay changed')
    print(sha(root/'result.json'),peak,scores)


if __name__ == '__main__':
    main()
