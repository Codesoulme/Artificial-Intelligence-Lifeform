"""Compare intact records, a one-token replacement and question-selected evidence."""
import argparse
from collections import defaultdict
from itertools import product
import math
from pathlib import Path
from statistics import median

from scripts import probe_spora_roster_names as prior

base, runner, audit, torch = prior.base, prior.runner, prior.audit, prior.torch
PARENT = runner.ROOT/'runs/research/spora-roster-names-v1-20261216/result.json'
PIN = 'b411e7e835565bb0dfac62f1092feef76cbbca38d3572fc5b9370fda2771dd03'
PAIRS = ('唐胡', '秦陆', '罗郭')
SCENES = (('校运会', '计时', '检录'), ('音乐节', '录音', '调音'))
ARMS = ('full', 'mask', 'select')
BITS = (0, 1)


def views(text):
    title, roster, a, b, question = text.splitlines()
    before, role = question.removesuffix('的人是').split('负责')
    if before != '根据这份分工表，' or not role or not question.endswith('的人是'):
        raise ValueError('Unsupported question')
    rows = (a, b)
    labels = [row.split('负责人：')[0] for row in rows]
    if labels.count(role) != 1 or any(row.count('负责人：') != 1 or not row.endswith('。') for row in rows):
        raise ValueError('Missing or duplicate evidence')
    idx = labels.index(role)
    masked = list(rows)
    masked[1-idx] = labels[1-idx]+'负责人：略。'
    return (text, '\n'.join([title, roster, *masked, question]),
            '\n'.join([title, roster, rows[idx], question]))


def cases():
    for pair, mode in product(PAIRS, prior.MODES):
        for scene, role, field, rev, slot, d in product(BITS, repeat=6):
            title, *roles = SCENES[scene]
            names = pair[::-1] if rev else pair
            truth = names[slot] if mode == 'relative' else pair[slot]
            value = f'名单第{slot+1}位' if mode == 'relative' else truth
            rows = [roles[role]+'负责人：'+value+'。', roles[1-role]+'负责人：'+pair[d]+'。']
            if field:
                rows.reverse()
            text = '\n'.join([title+'分工表', f'名单：{names[0]}和{names[1]}。', *rows,
                              f'根据这份分工表，负责{roles[role]}的人是'])
            yield (pair, mode, scene, role, field, rev, slot, d), views(text), truth


def prepare(tok):
    unique, inputs, endings, mapping = {}, [], [], []
    for key, texts, _ in cases():
        suffixes = [tok.encode(name+'。', add_special_tokens=False) for name in key[0]]
        if any(len(s) != 2 for s in suffixes) or suffixes[0][0] == suffixes[1][0]:
            raise ValueError('Unexpected ending')
        variants = [tok.encode(t, add_special_tokens=False) for t in texts]
        if sum(x != y for x,y in zip(*variants[:2], strict=True)) != 1 or len(variants[2]) >= len(variants[0]):
            raise ValueError('Unexpected evidence change')
        indices = []
        for text, ids in zip(texts, variants, strict=True):
            if tok.decode(ids) != text:
                raise ValueError('Unexpected prompt decoding')
            for name, end in zip(key[0], suffixes, strict=True):
                if tok.encode(text+name+'。', add_special_tokens=False) != ids+end:
                    raise ValueError('Unexpected suffix boundary')
            i = unique.setdefault(tuple(ids), len(inputs))
            if i == len(inputs):
                inputs.append(ids)
                endings.append(suffixes)
            elif endings[i] != suffixes:
                raise ValueError('Mismatched candidates')
            indices.append(i)
        mapping.append(indices)
    if len(inputs) != 672 or [len(set(col)) for col in zip(*mapping)] != [384, 192, 96]:
        raise ValueError('Unexpected input overlap')
    files = [Path(__file__), *(Path(m.__file__) for m in (prior, base, runner, runner.loader, base.study, audit))]
    return dict(parent=PIN, synthetic=True, publishable=False, model=runner.loader.WEIGHT_SHA,
                files={p.name: audit.sha(p) for p in files}, cap=runner.CAP, batch=prior.BATCH,
                inputs=inputs, endings=endings, mapping=mapping, limit=base.LIMIT, eos=tok.eos_token_id)


def run(plan, tok):
    model = runner.load_model()
    groups = defaultdict(list)
    for i, ids in enumerate(plan['inputs']):
        groups[len(ids)].append(i)
    rows = [None]*len(plan['inputs'])
    count = 0
    for indices in groups.values():
        for start in range(0, len(indices), prior.BATCH):
            batch = indices[start:start+prior.BATCH]
            part = prior.evaluate(model, tok, [plan['inputs'][i] for i in batch], [plan['endings'][i] for i in batch])
            for i, row in zip(batch, part, strict=True):
                rows[i] = row
            count += len(part)
            print('completed', count, 'of', len(rows), flush=True)
    return rows, torch.cuda.max_memory_allocated()


def decision(tok, pair, row):
    logs = row['logs']
    if len(logs) != 2 or any(len(v) != 2 or not all(math.isfinite(x) and x <= 0 for x in v) for v in logs):
        raise ValueError('Invalid score')
    if sum(math.exp(v[0]) for v in logs) > 1.00001:
        raise ValueError('Invalid first-token mass')
    a, b = map(sum, logs)
    name = None if a == b else pair[int(b > a)]
    text, status = base.first_sentence(tok, row['tokens'])
    short = text.strip().removesuffix('。') if status != 'truncated' else None
    return name, short, math.exp(a)+math.exp(b), status == 'truncated'


def summarize(tok, rows, plan):
    if len(rows) != len(plan['inputs']):
        raise ValueError('Missing outputs')
    groups = defaultdict(dict)
    for (key, _, truth), indices in zip(cases(), plan['mapping'], strict=True):
        pair, mode, scene, role, field, rev, slot, d = key
        baseline = None
        for arm, i in zip(ARMS, indices, strict=True):
            pick, short, mass, truncated = decision(tok, pair, rows[i])
            correct = pick == truth
            if arm == 'full':
                baseline = correct
            groups[mode,arm][pair,scene,role,field,d,rev,slot] = dict(
                correct=correct, short=short == truth, truncated=truncated, mass=mass,
                copied=pick == pair[d], conflict=truth != pair[d], lost=baseline and not correct,
                gained=correct and not baseline, tie=pick is None, index=i)
    report = {}
    for (mode, arm), items in groups.items():
        for order, fields in [('target_first', [0]), ('other_first', [1]), ('all', BITS)]:
            subset = {k:v for k,v in items.items() if k[3] in fields}
            cells = list(subset.values())
            result = {label: sum(c[label] for c in cells) for label in ('correct','short','copied','lost','gained','tie','truncated')}
            result.update(n=len(cells), unique=len({c['index'] for c in cells}),
                          conflict_correct=sum(c['correct'] and c['conflict'] for c in cells),
                          mass_median=median(c['mass'] for c in cells))
            for label in ('correct', 'short'):
                result[label+'_pairs'] = sum(all(subset[*k[:-2],r,k[-1]][label] for r in BITS)
                                              for k in subset if k[-2] == 0)
                result[label+'_four'] = sum(all(subset[*k[:-2],r,s][label] for r,s in product(BITS, repeat=2))
                                             for k in subset if k[-2:] == (0,0))
            report['_'.join((mode, arm, order))] = result
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    switch = cli.add_mutually_exclusive_group(required=True)
    switch.add_argument('--prepare', action='store_true')
    switch.add_argument('--run')
    switch.add_argument('--verify')
    args = cli.parse_args()
    torch.set_num_threads(2)
    audit.check_files()
    audit.pinned_json(PARENT, PIN)
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    plan = prepare(tok)
    path, out = args.root/'plan.json', args.root/'result.json'
    if args.prepare:
        args.root.mkdir(exist_ok=False)
        base.study.save(path, plan)
        print(audit.sha(path))
        return
    saved = audit.pinned_json(out, args.verify) if args.verify else None
    pin = args.run or saved['plan']
    if audit.pinned_json(path, pin) != plan:
        raise ValueError('Plan mismatch')
    if args.run:
        if out.exists():
            raise FileExistsError(out)
        rows, peak = run(plan, tok)
    else:
        rows, peak = saved['rows'], saved['peak']
    if not 0 < peak <= runner.CAP or prepare(tok) != plan:
        raise ValueError('Budget or source changed')
    result = dict(plan=pin, rows=rows, peak=peak, summary=summarize(tok, rows, plan))
    if args.run:
        base.study.save(out, result)
    elif result != saved:
        raise ValueError('Replay mismatch')
    print(audit.sha(out), peak)
    for key, data in result['summary'].items():
        if key.endswith('_all'):
            print(key, data)


if __name__ == '__main__':
    main()
