"""Single reversible SFT candidate on synthetic current-confirmation triples."""
import argparse
from itertools import product
from pathlib import Path
import random

from scripts import train_spora_receipt_pairs as local
from scripts import check_spora_confirmation_views as views
from scripts.audit_spora_confirmation_text import PIN, STUDY

runner, torch, base = views.runner, views.torch, views.base
sha, read, save = views.sha, views.read, views.save
CFG = dict(layer=23, projections=['q_proj', 'v_proj'], rank=4, alpha=4, seed=161226,
           lr=.001, steps=32, clip=1., optimizer='AdamW', decay=0., parameters=19456,
           cap=3560*1024**2, loss='mean of three per-sentence mean suffix cross-entropies')
SPLITS = {
    'train': ([('林霏','田禾'), ('赵辰','韦琳'), ('曹欣','梅洁'), ('张华','王刚')], ['检票','校对']),
    'near': ([('蒋尧','齐露'), ('邓琪','郑薇')], ['统筹','记分']),
    'far': ([('沈初','韩雪'), ('吴森','杨茜')], ['装箱','制图']),
}
EMPTY = views.probe.EMPTY


def triples(split):
    pairs, jobs = SPLITS[split]
    for pair, job, rev, other in product(pairs, jobs, range(2), range(2)):
        names = pair[::1-2*rev]
        trio = []
        for target in (*pair, EMPTY):
            if split == 'far':
                prompt = (f'成员为{names[0]}、{names[1]}。\n最初安排{pair[other]}做{job}。\n'
                          f'最新核实：{job}负责人为{target}。\n问题：目前核实的{job}负责人是谁？\n答：')
            else:
                prompt = views.probe.question(names, job, job+'由'+pair[other]+'负责', target)
            trio.append([prompt, target])
        yield trio


def suffix(tok, prompt, target):
    prefix = tok.encode(prompt, add_special_tokens=False)
    text = prompt+target+'。'
    whole = tok.encode(text, add_special_tokens=False)
    if whole[:len(prefix)] != prefix or tok.decode(whole) != text or len(whole) <= len(prefix):
        raise ValueError('Unstable suffix')
    return [prefix, whole[len(prefix):]]


def controls(tok):
    old = views.probe.source.pinned(STUDY/'result.json', PIN)
    data = views.probe.source.pinned(STUDY/'capture.json', old['capture'])
    plan = views.probe.source.pinned(STUDY/'plan.json', data['plan'])
    return [[tok.decode(plan['inputs'][r['inputs'][0]]), r['target']] for r in plan['rows']]


def prepare(tok):
    if any(local.cfg[k] != CFG[k] for k in ('layer','projections','rank','alpha','clip','cap')):
        raise ValueError('Unexpected adapter layout')
    train = list(triples('train'))
    groups = {s:[row for trio in triples(s) for row in trio] for s in ('near','far')}
    groups['old'] = controls(tok)
    groups['general'] = [[s, y] for s, y in [('问题：三加五等于几？\n答案：','八'),
                         ('问题：春夏秋冬中第三个季节是什么？\n答案：','秋'),
                         ('问题：水的化学式是什么？\n答案：','H2O'),
                         ('问题：红、绿、蓝三种颜色中排第二的是什么？\n答案：','绿'),
                         ('问题：四乘以五等于几？\n答案：','二十'),
                         ('问题：北京是哪个国家的首都？\n答案：','中国')]]
    prompts = [x for g in [*train,*groups.values()] for x,_ in g]
    if len(train) != CFG['steps'] or len(prompts) != len(set(prompts)):
        raise ValueError('Overlapping or incomplete splits')
    samples = [[suffix(tok,*row) for row in group] for group in train]
    ids = {s:[tok.encode(x, add_special_tokens=False) for x,_ in group] for s,group in groups.items()}
    files = [Path(__file__), *(Path(m.__file__) for m in (local, local.trial, local.trial.residual,
             views, views.probe, base, runner, runner.loader))]
    files.extend(runner.loader.MODEL/n for n in ('tokenizer.json','tokenizer_config.json','config.json'))
    return dict(config=CFG, parent=PIN, model=runner.loader.WEIGHT_SHA, synthetic=True, publishable=False,
                groups=groups, ids=ids, train=train, samples=samples, limit=base.LIMIT,
                files={p.name:sha(p) for p in files},
                gate='more complete strict triples on each held split, no lost strict correct or additional '
                     'truncations on any split, unchanged general tokens, exact unload and reload')


def sentence_loss(model, prefix, target):
    inputs = torch.tensor([prefix+target[:-1]], device='cuda')
    logits = model(input_ids=inputs, use_cache=False, logits_to_keep=len(target)).logits[0]
    return torch.nn.functional.cross_entropy(logits.float(), torch.tensor(target, device='cuda'))


def fit(model, params, samples):
    opt = torch.optim.AdamW(params.values(), lr=CFG['lr'], weight_decay=CFG['decay'])
    order = list(range(len(samples)))
    random.Random(CFG['seed']).shuffle(order)
    logs = []
    for i in order:
        opt.zero_grad(set_to_none=True)
        losses = []
        for prefix, target in samples[i]:
            loss = sentence_loss(model, prefix, target)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite suffix loss')
            (loss/3).backward()
            losses.append(loss.item())
        if any(p.grad is None for p in params.values()):
            raise ValueError('Missing gradient')
        norm = torch.nn.utils.clip_grad_norm_(params.values(), CFG['clip'], error_if_nonfinite=True).item()
        if not norm > 0:
            raise ValueError('Zero gradient')
        opt.step()
        logs.append(dict(index=i, losses=losses, norm=norm))
        if len(logs)%8 == 0:
            print('Steps', len(logs), flush=True)
    opt.zero_grad(set_to_none=True)
    return logs


def generate(model, tok, ids):
    result = {}
    for group, prompts in ids.items():
        result[group] = [base.generate(model,tok,row) for row in prompts]
        print(group, len(prompts), flush=True)
    return result


def grade(tok, plan, before, after):
    summary = {}
    passed = before['general'] == after['general']
    for split, rows in plan['groups'].items():
        def flags(tokens):
            preds, truncated = [], 0
            for ids, (_,target) in zip(tokens[split], rows, strict=True):
                text, status = base.first_sentence(tok, ids)
                truncated += status == 'truncated'
                preds.append(status != 'truncated' and text.strip().removesuffix('。') == target)
            return preds, truncated
        old, t0 = flags(before)
        new, t1 = flags(after)
        lost = sum(a and not b for a,b in zip(old,new))
        passed &= not lost and t1 <= t0
        stats = dict(total=len(rows), correct=[sum(old),sum(new)], lost=lost, truncated=[t0,t1])
        if split != 'general':
            pairs = [sum(all(pred[i:i+3]) for i in range(0,len(pred),3)) for pred in (old,new)]
            stats.update(triples=pairs, unknown=[sum(x[2::3]) for x in (old,new)])
            if split in ('near','far'):
                passed &= pairs[1] > pairs[0]
        summary[split] = stats
    return dict(summary=summary, passed=passed,
                general_equal=sum(a==b for a,b in zip(before['general'],after['general'],strict=True)))


def run(root, plan, model, tok):
    torch.manual_seed(CFG['seed'])
    before = generate(model, tok, plan['ids'])
    save(root/'before.json', before)
    zero = {'general':plan['ids']['general']}
    path = root/'residual.pt'
    with local.attach(model) as params:
        if sum(p.numel() for p in params.values()) != CFG['parameters']:
            raise ValueError('Parameter budget changed')
        if generate(model,tok,zero)['general'] != before['general']:
            raise ValueError('Initial adapter changed output')
        steps = fit(model, params, plan['samples'])
        if any(not torch.isfinite(p).all() for p in params.values()):
            raise ValueError('Nonfinite adapter')
        torch.save({k:p.detach().cpu() for k,p in params.items()}, path)
        save(root/'steps.json', dict(steps=steps, adapter=sha(path), parent=sha(root/'before.json')))
        after = generate(model, tok, plan['ids'])
        save(root/'after.json', after)
    if generate(model, tok, plan['ids']) != before:
        raise ValueError('Rollback did not restore parent')
    if prepare(tok) != plan or torch.cuda.max_memory_allocated() > CFG['cap']:
        raise ValueError('Changed material or memory overflow')
    report = grade(tok, plan, before, after)
    report.update(peak=torch.cuda.max_memory_allocated(), files={n:sha(root/n) for n in
                  ('plan.json','before.json','steps.json','residual.pt','after.json')})
    save(root/'result.json', report)
    return report


def verify(root, plan, model, tok, pin):
    report = views.probe.source.pinned(root/'result.json', pin)
    if any(sha(root/n) != value for n,value in report['files'].items()):
        raise ValueError('Changed evaluation assets')
    steps = read(root/'steps.json')
    if (sorted(row['index'] for row in steps['steps']) != list(range(CFG['steps']))
            or steps['adapter'] != sha(root/'residual.pt') or steps['parent'] != sha(root/'before.json')):
        raise ValueError('Unexpected update history')
    before, after = read(root/'before.json'), read(root/'after.json')
    if any(report[k] != v for k,v in grade(tok,plan,before,after).items()):
        raise ValueError('Inconsistent metrics')
    with local.attach(model) as params:
        local.restore(params,root/'residual.pt',steps['adapter'])
        if generate(model,tok,plan['ids']) != after:
            raise ValueError('Independent reload changed output')
    if generate(model,tok,plan['ids']) != before:
        raise ValueError('Independent rollback changed output')
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--train')
    action.add_argument('--verify')
    args = cli.parse_args()
    torch.set_num_threads(2)
    root = args.root
    tok = base.audit.transformers.AutoTokenizer.from_pretrained(runner.loader.MODEL, local_files_only=True)
    plan = prepare(tok)
    if args.prepare:
        root.mkdir(exist_ok=False)
        save(root/'plan.json', plan)
        print(sha(root/'plan.json'), len(plan['samples']), {k:len(v) for k,v in plan['groups'].items()})
        return
    if (read(root/'plan.json') != plan or sha(runner.loader.MODEL/'model.safetensors') != plan['model']
            or args.train and (sha(root/'plan.json') != args.train or any(f.name != 'plan.json' for f in root.iterdir()))):
        raise ValueError('Model, plan or run directory mismatch')
    model = runner.load_model()
    report = run(root,plan,model,tok) if args.train else verify(root,plan,model,tok,args.verify)
    if sha(runner.loader.MODEL/'model.safetensors') != plan['model']:
        raise ValueError('Parent changed')
    print(sha(root/'result.json'), report)


if __name__ == '__main__':
    main()
