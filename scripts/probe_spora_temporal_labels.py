"""Compare current snapshots with ordered, explicitly time-labelled receipts."""
import argparse
from itertools import product
from pathlib import Path

from scripts import probe_spora_dual_confirmation as dual

runner, base, torch = dual.runner, dual.base, dual.torch
sha, save, pinned = dual.sha, dual.save, dual.pinned
JOBS = dual.JOBS
NAMES = (('萧南','秦越'),('许川','贺青'),('盛宇','林妍'),('叶原','杜岚'))
STUDY = runner.ROOT/'runs/research/spora-temporal-labels-v1-20261217'
INITIAL = '2026-05-01'
TIMES = ('2026-05-02','2026-05-03')


def generated_events():
    return [[dual.branches(names)[2*active[0]+active[1]] for active in ((0,1),(1,0))]
            for names in NAMES]


def scenarios(events):
    for i,names in enumerate(NAMES):
        for j,active in enumerate(((0,1),(1,0))):
            yield names,active,events[i][j]


def chronology(log,names,active,annotation):
    records = []
    by_id = {row['event_id']:row for row in log}
    for i,job in enumerate(JOBS):
        confirm = by_id[f'confirm{i}']['payload']['request']
        if (confirm['action'] != 'report' or confirm['value'] != f'["person","{names[i]}"]'
                or confirm['observed'] != TIMES[0] or confirm['effective'] != INITIAL):
            raise ValueError('Confirmation receipt disagrees with fixture')
        if annotation == 'neutral':
            suffix = '〔记录〕'
        elif annotation == 'temporal':
            suffix = '〔当前〕' if active[i] else '〔历史〕'
        else:
            suffix = ''
        records.append(f'{TIMES[0]}，{job}负责人确认为{names[i]}{suffix}。')
    for i,job in enumerate(JOBS):
        if active[i]:
            if f'undo{i}' in by_id:
                raise ValueError('Unexpected withdrawal receipt')
            continue
        undo = by_id[f'undo{i}']['payload']['request']
        if (undo['action'] != 'withdraw' or undo['target'] != f'confirm{i}'
                or undo['observed'] != TIMES[1]):
            raise ValueError('Withdrawal does not target this confirmation')
        records.append(f'{TIMES[1]}，{job}负责人的确认已撤回。')
    return records


def material(events):
    rows = []
    for names,active,log in scenarios(events):
        # The imported replay checker validates both historical and current projections.
        dual.snapshot(log,names,active)
        timeline = chronology(log,names,active,None)
        neutral = chronology(log,names,active,'neutral')
        labelled = chronology(log,names,active,'temporal')
        snapshot = dual.snapshot(log,names,active)
        for i,job in enumerate(JOBS):
            variants = [('snapshot','\n'.join(snapshot)),('timeline','\n'.join(timeline)),
                        ('neutral_labels','\n'.join(neutral)),('temporal_labels','\n'.join(labelled))]
            for kind,body in variants:
                prompt = f'{body}\n截至{TIMES[1]}，{job}负责人的确认状态是什么？\n答案：'
                rows.append(dict(names=list(names),active=list(active),target=job,view=kind,
                                 as_of=TIMES[1],receipt=log[-1]['event_hash'],prompt=prompt))
    if len(rows) != 64 or len({r['prompt'] for r in rows}) != len(rows):
        raise ValueError('Incomplete or duplicate design')
    return rows


def plan(root,tok):
    events_digest = sha(root/'events.json')
    events = pinned(root/'events.json',events_digest)
    rows = material(events)
    for row in rows:
        prompt = row.pop('prompt')
        ids = tok.encode(prompt,add_special_tokens=False)
        if tok.decode(ids) != prompt:
            raise ValueError('Tokenizer changed an input')
        row['tokens'] = ids
    by_view = {(tuple(r['names']),tuple(r['active']),r['target'],r['as_of'],r['view']):len(r['tokens'])
               for r in rows}
    for key,length in by_view.items():
        names,active,target,when,view = key
        if view == 'neutral_labels' and length != by_view[names,active,target,when,'temporal_labels']:
            raise ValueError('Temporal label is not token-length matched')
    paths = [Path(__file__), *(Path(m.__file__) for m in
             (dual,dual.previous,dual.audit,dual.audit.review,dual.provenance,
              dual.repair,dual.projection,base,runner,runner.loader)),
             *(runner.loader.MODEL/n for n in ('config.json','tokenizer.json','tokenizer_config.json'))]
    return dict(events_sha256=events_digest,model=runner.loader.WEIGHT_SHA,
                files={p.name:sha(p) for p in paths},rows=rows,
                limit=base.LIMIT,cap=runner.CAP,synthetic=True,publishable=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--verify')
    args = parser.parse_args()
    root = args.root
    torch.set_num_threads(2)
    tok = base.audit.transformers.AutoTokenizer.from_pretrained(runner.loader.MODEL,local_files_only=True)
    if args.run:
        root.mkdir(exist_ok=False)
        save(root/'events.json',generated_events())
        protocol = plan(root,tok)
        save(root/'plan.json',protocol)
    else:
        report = pinned(root/'result.json',args.verify)
        protocol = pinned(root/'plan.json',report['plan'])
        if plan(root,tok) != protocol:
            raise ValueError('Plan drift')
    plan_digest = sha(root/'plan.json')
    weights = runner.loader.MODEL/'model.safetensors'
    if sha(weights) != protocol['model']:
        raise ValueError('Backbone changed')
    model = runner.load_model()
    outputs = [None]*len(protocol['rows'])
    order = range(len(outputs)) if args.run else reversed(range(len(outputs)))
    for n,i in enumerate(order,1):
        tokens = base.generate(model,tok,protocol['rows'][i]['tokens'])
        _,status = base.first_sentence(tok,tokens)
        outputs[i] = dict(tokens=tokens,truncated=status=='truncated')
        if n%20 == 0:
            print(n,'of',len(outputs),flush=True)
    peak = torch.cuda.max_memory_allocated()
    if (peak > runner.CAP or plan(root,tok) != protocol or sha(root/'plan.json') != plan_digest
            or sha(weights) != protocol['model']):
        raise ValueError('Run integrity failure')
    if args.run:
        save(root/'outputs.json',outputs)
        save(root/'result.json',dict(plan=plan_digest,outputs=sha(root/'outputs.json'),peak=peak))
    elif outputs != pinned(root/'outputs.json',report['outputs']):
        raise ValueError('Replay mismatch')
    print(sha(root/'result.json'),peak)


if __name__ == '__main__':
    main()
