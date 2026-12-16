"""Factorial withdrawal of two confirmed roles, with paired free continuations."""
import argparse
from itertools import product
from pathlib import Path

from scripts import probe_spora_correction_provenance as previous
from spora import research_bitemporal_repair as repair
from spora import research_roster_projection as projection

audit, provenance, runner = previous.audit, previous.provenance, previous.runner
base, torch = previous.base, runner.torch
sha, save, pinned = previous.sha, previous.save, previous.pinned
JOBS = ('录音','配音')
PAIRS = (('唐舒','罗毅'),('江晨','潘晴'))
LABELS = ('已撤销','仍有效')
QUESTIONS = ('{}负责人的确认是否仍然有效？','{}目前确认的负责人是谁？')


def scenarios():
    for pair, swap in product(PAIRS, range(2)):
        yield pair[::1-2*swap]


def branches(names):
    book = audit.RepairBook(audit.change)
    sources = []
    for i, job in enumerate(JOBS):
        book.submit(f'source{i}','studio',audit.review.source_field(job),audit.DAY,
                    effective=audit.DAY,action='report',source='user_statement',value=job+'待定')
    for i, job in enumerate(JOBS):
        pin = book.ledger.ledger_head_hash
        source = audit.review.source_at(book,'studio',job,audit.DAY,through_hash=pin)
        sources.append(source)
        audit.review.correct(book,source,f'confirm{i}',audit.FEEDBACK,through_hash=pin,person=names[i])
    logs = []
    for active in product(range(2),repeat=2):
        branch = audit.RepairBook.replay(book.ledger.ledger_events,audit.change)
        for i, keep in enumerate(active):
            if not keep:
                audit.review.withdraw(branch,sources[i],f'undo{i}',audit.LATE,
                                      through_hash=branch.ledger.ledger_head_hash,target=f'confirm{i}')
        logs.append(branch.ledger.ledger_events)
    return logs


def snapshot(log, names, active):
    book = audit.RepairBook.replay(log,audit.change,mode='full')
    pin = book.ledger.ledger_head_hash
    lines = []
    for i, job in enumerate(JOBS):
        def query(day):
            return provenance.explain(book,'studio',job,audit.DAY,through_hash=pin,known_by=day)
        old, current = query(audit.FEEDBACK),query(audit.LATE)
        if (old.status != 'direct' or old.person != names[i] or old.assignment != f'confirm{i}' or
                old.source != current.source or old.assignment != current.assignment or
                current.status != ('direct' if active[i] else 'withdrawn') or
                current.person != (names[i] if active[i] else None) or
                current.withdrawal != (None if active[i] else f'undo{i}')):
            raise ValueError('Receipt and expected branch differ')
        # Historical names are deliberately visible in both arms, never inferred from a withdrawn value.
        label = LABELS[current.status == 'direct']
        lines.append(f'{job}负责人原为{old.person}，确认{label}。')
    return lines


def material(histories):
    prompts, rows = [], []
    for scene, (names,logs) in enumerate(zip(scenarios(),histories,strict=True)):
        for active, log in zip(product(range(2),repeat=2),logs,strict=True):
            if log[:4] != logs[0][:4] or len(log) != 6-sum(active):
                raise ValueError('Unmatched histories')
            lines = snapshot(log,names,active)
            for reverse, target in product(range(2),repeat=2):
                body = '\n'.join(lines[::1-2*reverse])+'\n问题：'
                rows.append(dict(scene=scene,active=list(active),reverse=reverse,target=target,
                                 receipt=log[-1]['event_hash'],names=list(names),start=len(prompts)))
                prompts.extend(body+q.format(JOBS[target])+'\n答案：' for q in QUESTIONS)
    if len(set(prompts)) != len(prompts) or len(prompts) != 128:
        raise ValueError('Duplicate or incomplete factorial design')
    return prompts,rows


def plan(root,tok):
    prompts,rows = material(previous.prior.read(root/'events.json'))
    def encode(text):
        return tok.encode(text,add_special_tokens=False)
    ids = [encode(x) for x in prompts]
    if any(tok.decode(v) != p for p,v in zip(prompts,ids,strict=True)):
        raise ValueError('Tokenizer changed the prompt')
    if any(len({len(v) for v in ids[k::2]}) != 1 for k in range(2)):
        raise ValueError('Unmatched token lengths')
    labels = ['有效','无效']
    tokens = [encode(label) for label in labels]
    if any(len(t) != 1 or encode(p+s) != v+t for p,v in zip(prompts[::2],ids[::2],strict=True)
           for s,t in zip(labels,tokens,strict=True)):
        raise ValueError('Unexpected status token boundary')
    paths = [Path(__file__), *(Path(m.__file__) for m in (previous, audit, audit.review, provenance,
             repair, projection, base, runner, runner.loader)), *(runner.loader.MODEL/n for n in
             ('config.json','tokenizer.json','tokenizer_config.json'))]
    return dict(inputs=ids,rows=rows,events=sha(root/'events.json'),model=runner.loader.WEIGHT_SHA,
                files={p.name:sha(p) for p in paths},labels=labels,label_ids=[t[0] for t in tokens],
                limit=base.LIMIT,cap=runner.CAP,synthetic=True,publishable=False)


def capture(model,tok,protocol,reverse):
    inputs = protocol['inputs']
    outputs = [None]*len(inputs)
    first = []
    def observe(module,args,out):
        if not first:
            logits = out.logits[0,-1].float()
            first.append(logits.log_softmax(-1)[protocol['label_ids']].tolist())
    hook = model.register_forward_hook(observe)
    try:
        for n,i in enumerate(reversed(range(len(inputs))) if reverse else range(len(inputs)),1):
            first.clear()
            tokens = base.generate(model,tok,inputs[i])
            _,status = base.first_sentence(tok,tokens)
            outputs[i] = dict(tokens=tokens,truncated=status=='truncated',
                              status_logp=first[0] if i%2 == 0 else None)
            if n%32 == 0:
                print(n,'of',len(inputs),flush=True)
    finally:
        hook.remove()
    return outputs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--verify')
    args = cli.parse_args()
    root = args.root
    torch.set_num_threads(2)
    tok = base.audit.transformers.AutoTokenizer.from_pretrained(runner.loader.MODEL,local_files_only=True)
    if args.run:
        root.mkdir(exist_ok=False)
        save(root/'events.json',[branches(names) for names in scenarios()])
        protocol = plan(root,tok)
        save(root/'plan.json',protocol)
    else:
        report = pinned(root/'result.json',args.verify)
        protocol = pinned(root/'plan.json',report['plan'])
        if protocol != plan(root,tok):
            raise ValueError('Plan drift')
    weights = runner.loader.MODEL/'model.safetensors'
    if sha(weights) != protocol['model']:
        raise ValueError('Changed weights')
    model = runner.load_model()
    outputs = capture(model,tok,protocol,not args.run)
    peak = torch.cuda.max_memory_allocated()
    if peak > runner.CAP or sha(weights) != protocol['model'] or plan(root,tok) != protocol:
        raise ValueError('Run integrity failure')
    if args.run:
        save(root/'outputs.json',outputs)
        save(root/'result.json',dict(plan=sha(root/'plan.json'),outputs=sha(root/'outputs.json'),peak=peak))
    elif outputs != pinned(root/'outputs.json',report['outputs']):
        raise ValueError('Replay drift')
    print(sha(root/'result.json'),peak)


if __name__ == '__main__':
    main()
