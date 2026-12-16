"""Replay a frozen confirmation candidate with swapped and absent rosters."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from scripts import audit_spora_confirmation_training as prior
from scripts import train_spora_confirmation as trial

runner, torch, sha, save = trial.runner, trial.torch, trial.sha, trial.save
PAIRS = (('陆遥','贺宁'), ('孟宇','苏晓'))
JOBS = ('签到','采编')
ARMS = ('forward','reverse','absent')


def cases():
    for pair, job, old in product(PAIRS, JOBS, range(2)):
        record = job+'由'+pair[old]+'负责'
        for target in (*pair, trial.EMPTY):
            first, second = [trial.views.probe.question(names, job, record, target)
                             for names in (pair, pair[::-1])]
            yield pair, job, target, [first, second, first.split('\n',1)[1]]


def plan(tok):
    report = prior.pinned(prior.STUDY/'result.json', prior.PIN)
    parent = prior.pinned(prior.STUDY/'plan.json', report['files']['plan.json'])
    if parent != trial.prepare(tok):
        raise ValueError('Changed training inputs')
    words = {n for pair in PAIRS for n in pair} | set(JOBS)
    if any(w in q for g in [*parent['train'], *parent['groups'].values()] for q,_ in g for w in words):
        raise ValueError('Reused name or job')
    prompts = [q for *_, group in cases() for q in group]
    ids = [tok.encode(q, add_special_tokens=False) for q in prompts]
    if len(set(prompts)) != 72 or any(tok.decode(i) != q for i,q in zip(ids,prompts,strict=True)):
        raise ValueError('Unexpected test inputs')
    return dict(parent=prior.PIN, adapter=report['files']['residual.pt'], model=parent['model'],
                script=sha(Path(__file__)), audit=sha(Path(prior.__file__)), inputs=ids,
                arms=list(ARMS), synthetic=True, publishable=False, limit=parent['limit'])


def summarize(answers):
    stats = Counter()
    review = []
    if len(answers) != 3*len(list(cases())):
        raise ValueError('Incomplete observations')
    for i, (names, job, target, _) in enumerate(cases()):
        kind = 'unknown' if target == trial.EMPTY else 'named'
        values = []
        for j, arm in enumerate(ARMS):
            text, status = answers[3*i+j]
            ended = status != 'truncated'
            stats[arm+'_truncated'] += not ended
            stats[kind+'_'+arm+'_strict'] += ended and text.strip().removesuffix('。') == target
            try:
                value = prior.meaning(text, job, names) if ended else None
            except ValueError:
                value = None
            if value is None:
                review.append([3*i+j,text])
            values.append(value)
            stats[kind+'_'+arm+'_content'] += value == target
        a,b,c = values
        if None in (a,b):
            category = 'unresolved'
        elif a == b == target:
            category = 'both_correct'
        elif target in (a,b):
            category = 'one_correct'
        else:
            category = 'same_wrong' if a == b else 'different_wrong'
        stats[kind+'_'+category] += 1
        stats[kind+'_all_views'] += a == b == c == target
        stats[kind+'_first_each_time'] += (a,b) == names
        stats[kind+'_second_each_time'] += (b,a) == names
    return dict(counts=dict(stats), review=review)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--verify')
    args = cli.parse_args()
    torch.set_num_threads(2)
    tok = trial.base.audit.transformers.AutoTokenizer.from_pretrained(runner.loader.MODEL, local_files_only=True)
    protocol = plan(tok)
    root = args.root
    if args.run:
        root.mkdir(exist_ok=False)
        save(root/'plan.json', protocol)
    else:
        result = prior.pinned(root/'result.json', args.verify)
        if prior.pinned(root/'plan.json', result['plan']) != protocol:
            raise ValueError('Changed plan')
    weights = runner.loader.MODEL/'model.safetensors'
    if sha(weights) != protocol['model']:
        raise ValueError('Changed backbone')
    model = runner.load_model()
    def collect(arm):
        return trial.generate(model, tok, {arm:protocol['inputs']})[arm]
    outputs = {}
    if args.run:
        outputs['base'] = collect('base')
    with trial.local.attach(model) as params:
        trial.local.restore(params, prior.STUDY/'residual.pt', protocol['adapter'])
        outputs['candidate'] = collect('candidate')
    if args.verify:
        outputs['base'] = collect('base')
    if sha(weights) != protocol['model'] or plan(tok) != protocol or torch.cuda.max_memory_allocated() > runner.CAP:
        raise ValueError('Environment changed or memory exceeded')
    summary = {k:summarize([trial.base.first_sentence(tok, row) for row in rows]) for k,rows in outputs.items()}
    if args.run:
        save(root/'outputs.json', outputs)
        save(root/'result.json', dict(plan=sha(root/'plan.json'), outputs=sha(root/'outputs.json'),
                                     peak=torch.cuda.max_memory_allocated(), summary=summary))
    elif prior.pinned(root/'outputs.json', result['outputs']) != outputs or summary != result['summary']:
        raise ValueError('Replay changed')
    print(sha(root/'result.json'), summary)


if __name__ == '__main__':
    main()
