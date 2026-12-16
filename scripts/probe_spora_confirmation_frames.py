"""Cross three question frames with single and reordered dual receipt views."""
import argparse
from itertools import product
from pathlib import Path

from scripts import probe_spora_dual_confirmation as dual

runner, base, torch = dual.runner, dual.base, dual.torch
sha, save, pinned = dual.sha, dual.save, dual.pinned
NAMES = ('周宁','严松')
FRAMES = ('是否仍然有效','是否已经撤销','目前是什么状态')
STUDY = runner.ROOT/'runs/research/spora-confirmation-frames-v1-20261217'


def material(histories):
    rows = []
    for swap,logs in zip(range(2),histories,strict=True):
        names = NAMES[::1-2*swap]
        for active,log in zip(product(range(2),repeat=2),logs,strict=True):
            if log[:4] != logs[0][:4] or len(log) != 6-sum(active):
                raise ValueError('Unexpected history')
            lines = dual.snapshot(log,names,active)
            for target in range(2):
                other = 1-target
                views = [(0,1),(1,0)]
                # Both branches give the same single row. Generate it only once.
                if not active[other]:
                    views.append((target,))
                for view,frame in product(views,FRAMES):
                    body = '\n'.join(lines[k] for k in view)
                    question = f'问题：{dual.JOBS[target]}负责人的确认{frame}？\n答案：'
                    rows.append(dict(prompt=body+'\n'+question,receipt=log[-1]['event_hash']))
    if len(rows) != 120 or len({r['prompt'] for r in rows}) != 120:
        raise ValueError('Incomplete or duplicate observations')
    return rows


def plan(root,tok):
    rows = material(dual.previous.prior.read(root/'events.json'))
    for row in rows:
        prompt = row.pop('prompt')
        ids = tok.encode(prompt,add_special_tokens=False)
        if tok.decode(ids) != prompt or len(ids) != {2:23,3:34}[prompt.count('\n')]:
            raise ValueError(f'Unmatched prompt length: {len(ids)}')
        row['tokens'] = ids
    paths = [Path(__file__), *(Path(m.__file__) for m in (dual,dual.previous,dual.audit,
             dual.audit.review,dual.provenance,dual.repair,dual.projection,base,runner,runner.loader)),
             *(runner.loader.MODEL/n for n in ('config.json','tokenizer.json','tokenizer_config.json'))]
    return dict(rows=rows,events=sha(root/'events.json'),model=runner.loader.WEIGHT_SHA,
                files={p.name:sha(p) for p in paths},limit=base.LIMIT,cap=runner.CAP,
                synthetic=True,publishable=False)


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
        save(root/'events.json',[dual.branches(names) for names in (NAMES,NAMES[::-1])])
        protocol = plan(root,tok)
        save(root/'plan.json',protocol)
    else:
        report = pinned(root/'result.json',args.verify)
        protocol = pinned(root/'plan.json',report['plan'])
        if plan(root,tok) != protocol:
            raise ValueError('Changed protocol')
    digest = sha(root/'plan.json')
    weights = runner.loader.MODEL/'model.safetensors'
    if sha(weights) != protocol['model']:
        raise ValueError('Changed model')
    model = runner.load_model()
    rows = protocol['rows']
    outputs = [None]*len(rows)
    order = range(len(rows))
    for n,i in enumerate(order if args.run else reversed(order),1):
        tokens = base.generate(model,tok,rows[i]['tokens'])
        _,status = base.first_sentence(tok,tokens)
        outputs[i] = dict(tokens=tokens,truncated=status=='truncated')
        if n%30 == 0:
            print(n,'of',len(rows),flush=True)
    peak = torch.cuda.max_memory_allocated()
    if (peak > runner.CAP or plan(root,tok) != protocol or sha(root/'plan.json') != digest
            or sha(weights) != protocol['model']):
        raise ValueError('Run integrity failure')
    if args.run:
        save(root/'outputs.json',outputs)
        save(root/'result.json',dict(plan=digest,outputs=sha(root/'outputs.json'),peak=peak))
    elif outputs != pinned(root/'outputs.json',report['outputs']):
        raise ValueError('Replay mismatch')
    print(sha(root/'result.json'),peak)


if __name__ == '__main__':
    main()
