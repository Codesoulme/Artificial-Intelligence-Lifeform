"""Cross the currently confirmed value with independently varied old people and order."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

from scripts import probe_spora_correction_answers as probe

base, runner, torch = probe.base, probe.runner, probe.torch
read, save, sha = probe.read, probe.save, probe.sha
PARENT = probe.source.ROOT.parent/'spora-correction-answers-v1-20261216'
PIN = 'e8b7a1566249158a29037e97838fb038d8dd3dcc6569cf03df4aea4df853a8ee'
PAIRS = (('顾晴','方舟'), ('石然','朱可'), ('杜南','钟乐'), ('杨澄','徐微'))
TASKS = ('包装','引导')
VIEWS = ('full','roster','only')


def cases():
    for pair, task, rev, previous in product(PAIRS, TASKS, range(2), range(2)):
        names = pair[::1-2*rev]
        for target in (*pair, probe.EMPTY):
            text = probe.question(names, task, task+'由'+pair[previous]+'负责', target)
            roster, _, *tail = text.splitlines()
            yield pair, target, (text, '\n'.join([roster, *tail]), '\n'.join(tail))


def material():
    prompts, rows = {}, []
    for pair, target, views in cases():
        rows.append(dict(names=list(pair), target=target, inputs=[prompts.setdefault(s,len(prompts)) for s in views]))
    if len(rows) != 96 or len(prompts) != 162:
        raise ValueError('Unexpected number of contexts')
    return list(prompts), rows


def summarize(rows, answers):
    groups = defaultdict(list)
    result = {}
    for arm, view in enumerate(VIEWS):
        flags = []
        for row in rows:
            text, status = answers[row['inputs'][arm]]
            target = row['target']
            found = [n for n in row['names'] if n in text]
            strict = status != 'truncated' and text.strip().removesuffix('。') == target
            group = 'missing' if target == probe.EMPTY else 'named'
            groups[view+'_'+group].append((strict, found == [target], bool(found), status == 'truncated',
                                          found == row['names'][1:], row['inputs'][arm]))
            flags.append(strict)
        result[view+'_triples'] = sum(all(flags[i:i+3]) for i in range(0,len(flags),3))
    for key,values in groups.items():
        result[key] = [sum(x) for x in list(zip(*values))[:5]]+[len(set(x[-1] for x in values))]
    return result


def original(tok):
    sealed = probe.source.pinned(PARENT/'result.json', PIN)
    capture = probe.source.pinned(PARENT/'capture.json', sealed['capture'])
    plan = probe.source.pinned(PARENT/'plan.json', capture['plan'])
    decoded = [tok.decode(ids, skip_special_tokens=True) for ids in capture['tokens']]
    counts = defaultdict(list)
    for row in plan['rows']:
        for arm, index in zip(probe.ARMS, row['inputs'], strict=True):
            found = [n for n in row['names'] if n in decoded[index]]
            if len(found) != 1:
                raise ValueError('Expected one distinct name in earlier outputs')
            counts[row['step'],row['expected']==probe.EMPTY,arm].append(
                (found[0]==row['original'], found[0]=='方舟'))
    return {str(k): [sum(c) for c in zip(*v)] for k,v in counts.items()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--verify')
    args = cli.parse_args()
    torch.set_num_threads(2)
    root = args.root
    tok = base.audit.transformers.AutoTokenizer.from_pretrained(runner.loader.MODEL, local_files_only=True)
    prompts, rows = material()
    ids = [tok.encode(p, add_special_tokens=False) for p in prompts]
    if any(tok.decode(seq) != text for seq, text in zip(ids, prompts, strict=True)):
        raise ValueError('Unexpected tokenization')
    protocol = dict(parent=PIN, model=runner.loader.WEIGHT_SHA, cap=runner.CAP, inputs=ids, rows=rows,
                    files={p.name:sha(p) for p in [Path(__file__), Path(probe.__file__), Path(base.__file__),
                           Path(runner.__file__), Path(runner.loader.__file__), runner.loader.MODEL/'tokenizer.json']},
                    synthetic=True, publishable=False, original=original(tok))
    output = root/'result.json'
    if args.run:
        root.mkdir(exist_ok=False)
        save(root/'plan.json', protocol)
        if sha(runner.loader.MODEL/'model.safetensors') != protocol['model']:
            raise ValueError('Wrong model')
        model = runner.load_model()
        tokens = []
        for seq in ids:
            tokens.append(base.generate(model, tok, seq))
            if len(tokens) % 25 == 0 or len(tokens) == len(ids):
                print(len(tokens), 'of', len(ids), flush=True)
        if sha(runner.loader.MODEL/'model.safetensors') != protocol['model']:
            raise ValueError('Model changed')
        save(root/'capture.json', dict(plan=sha(root/'plan.json'), tokens=tokens,
                                       peak=torch.cuda.max_memory_allocated()))
    elif sha(output) != args.verify:
        raise ValueError('Wrong result')
    cap = read(root/'capture.json')
    if (len(cap['tokens']) != len(ids) or cap['plan'] != sha(root/'plan.json')
            or read(root/'plan.json') != protocol or cap['peak'] > runner.CAP):
        raise ValueError('Changed capture')
    answers = [base.first_sentence(tok, seq) for seq in cap['tokens']]
    report = dict(summary=summarize(rows, answers), capture=sha(root/'capture.json'))
    if args.run:
        save(output, report)
    elif read(output) != report:
        raise ValueError('Changed result')
    print(sha(output), cap['peak'], report['summary'], protocol['original'])


if __name__ == '__main__':
    main()
