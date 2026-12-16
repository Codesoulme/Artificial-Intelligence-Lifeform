"""Test a frozen receipt readout with a local two-outcome counterfactual."""
import argparse
from pathlib import Path
import re
import time

from scripts import probe_spora_terminal_binding as base
from scripts import score_spora_terminal_binding as original

torch, study, audit = base.torch, base.study, base.audit
SOURCE = base.runner.ROOT/'runs/research/spora-terminal-binding-v1-20261216'
NAMES = (('琵琶课', '油画课'), ('曲艺课', '水彩课'), ('拳击课', '围棋研习班'), ('古筝课', '摄影研习班'))
QUESTIONS = ('根据记录，{}现在几点开始？', '我想知道{}的开课时间，最后定在几点？')


def flip(question):
    def reverse(match):
        return '拒绝' if match[0] == '成功' else '成功'

    twin, count = re.subn(r'(?<=改期结果：)(成功|拒绝)(?=。)', reverse, question)
    if count != 2:
        raise ValueError('Expected exactly two terminal results')
    return twin


def cases(form):
    for group, names in enumerate(NAMES, 4):
        times = [(408+group*13, 540+group*13), (1017+group*11, 910+group*11)]
        prefix = ''
        for name, pair in zip(names, times, strict=True):
            a, b = pair if group % 2 else pair[::-1]
            prefix += f'{name}原定{base.grid.flow.clock(a)}开始。{name}改到{base.grid.flow.clock(b)}的申请已受理。'
        for order in ((0, 1), (1, 0)):
            for target in (0, 1):
                for mask in ('00', '01', '10', '11'):
                    bits = [int(flag) for flag in mask]
                    history = prefix+''.join(names[j]+'改期结果：'+('成功。' if bits[j] else '拒绝。') for j in order)
                    yield dict(question=history+'\n'+QUESTIONS[form].format(names[target]),
                               group=group, split='test', first=order[0], target=target,
                               own=bits[target], other=bits[1-target], earliest=bits[order[0]], latest=bits[order[1]])


def prepare(tok):
    prior = audit.pinned_json(SOURCE/'result.json', original.RESULT)
    plan, _ = base.prepare(tok)
    if (plan != audit.pinned_json(SOURCE/'plan.json', original.PLAN) or prior['protocol']['plan'] != original.PLAN
            or prior['vectors'] != audit.sha(SOURCE/'vectors.pt')):
        raise ValueError('Source drift')
    names = {name for pair in NAMES for name in pair}
    if len(names) != 8 or names & {name for pair in base.TRAIN+base.TEST for name in pair}:
        raise ValueError('Overlapping courses')
    rows = list(cases(0))+list(cases(1))
    prompts = list(study.receipt.prompts(tok, rows, True))
    if len(set(map(tuple, prompts))) != 128:
        raise ValueError('Repeated input')
    for i in range(0, 128, 16):
        base.grid.pairs.check_pairs(prompts[i:i+16])
    # Deduplicate exact counterfactuals by text, without looking at any label.
    index = {r['question']: i for i, r in enumerate(rows)}
    twins = [index[flip(r['question'])] for r in rows]
    if any(twins[j] != i or i == j for i, j in enumerate(twins)):
        raise ValueError('Unexpected pairing')
    return dict(parent=original.RESULT, script=audit.sha(Path(__file__)), rows=rows, twins=twins,
                inputs=study.sha(prompts), model=plan['model'], cap=plan['cap'], layer=base.LAYER,
                ridge=base.ui.RIDGE, synthetic=True, updates=0,
                review='No new fitting data. Compare raw, first, last and both-receipts-flipped '
                       'score differences by wording. Require more correct and more mixed target swaps '
                       'than each baseline in both forms. No layer or threshold search.'), prompts


def measure(rows, twins, scores):
    if len(rows) != 128 or len(twins) != 128 or len(scores) != 128:
        raise ValueError('Incomplete contrast')
    if any(rows[j]['question'] != flip(row['question']) for j, row in zip(twins, rows, strict=True)):
        raise ValueError('Wrong contrast')
    differences = [v-scores[j] for v, j in zip(scores, twins, strict=True)]
    results = []
    for start in (0, 64):
        part = slice(start, start+64)
        block = rows[part]
        group = {key: base.metrics(block, [r[key] for r in block]) for key in ('earliest', 'latest')}
        for key, values in [('raw', scores), ('contrast', differences)]:
            pred = [int(v > 0) if v else None for v in values[part]]
            group[key] = dict(**base.metrics(block, pred), ties=pred.count(None))
        group['improved'] = all(group['contrast'][metric] > group[k][metric]
                                for k in ('raw', 'earliest', 'latest') for metric in ('correct', 'switch_target'))
        results.append(group)
    return results


def run(root, collect=None, verify=None):
    started = time.perf_counter()
    tok = base.grid.prior.setup()
    plan, prompts = prepare(tok)
    path, output, vectors = root/'plan.json', root/'result.json', root/'vectors.pt'
    if not collect and not verify:
        root.mkdir(exist_ok=False)
        study.save(path, plan)
        print('Plan', audit.sha(path))
        return
    saved = audit.pinned_json(output, verify) if verify else None
    pin = collect or saved['protocol']['plan']
    protocol = base.runner.manifest(pin)
    if plan != audit.pinned_json(path, pin) or (saved and protocol != saved['protocol']):
        raise ValueError('Plan drift')
    if collect:
        if set(root.iterdir()) != {path}:
            raise FileExistsError('Fresh plan required')
        features = base.capture(base.runner.load_model(), prompts)
        with vectors.open('xb') as stream:
            torch.save(features, stream)
    else:
        if audit.sha(vectors) != saved['vectors']:
            raise ValueError('Changed feature file')
        features = torch.load(vectors, map_location='cpu', weights_only=True)
    source = torch.load(SOURCE/'vectors.pt', map_location='cpu', weights_only=True)[:64]
    labels = torch.tensor([r['own']*2-1 for r in list(base.rows())[:64]])
    values = base.ridge.fit_ridge(source, labels, features, base.ui.RIDGE)
    if not torch.isfinite(values).all():
        raise ValueError('Nonfinite readout')
    scores = values.tolist()
    results = measure(plan['rows'], plan['twins'], scores)
    peak = saved['peak'] if saved else torch.cuda.max_memory_allocated()
    audit.check_files()
    if not 0 < peak <= plan['cap'] or prepare(tok)[0] != plan or audit.sha(path) != pin:
        raise ValueError('Budget or source drift')
    if collect:
        study.save(output, dict(protocol=protocol, vectors=audit.sha(vectors), results=results, scores=scores,
                                peak=peak, seconds=time.perf_counter()-started))
        print('Result', audit.sha(output))
    elif (results, scores) != (saved['results'], saved['scores']):
        raise ValueError('Changed scores')
    for form in results:
        print(form)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--collect')
    mode.add_argument('--verify')
    run(**vars(parser.parse_args()))
