"""Probe target-specific receipt status before generation on disjoint synthetic activities."""
import argparse
from pathlib import Path
import time

from scripts import audit_spora_terminal_grid as grid
from scripts import audit_spora_ui_readout as ui
from scripts import deepseek_spora_ttt_state_separability_audit as ridge

runner, study, audit, torch = grid.runner, grid.study, grid.audit, grid.prior.torch
TRAIN = (('花艺课', '雕塑课'), ('法语课', '美术课'), ('模型课', '国画课'), ('棋艺课', '短跑课'))
TEST = (('乐理课', '攀岩课'), ('长笛课', '写作课'), ('木工课', '沙画课'), ('素描课', '德语课'))
LAYER = 21


def rows():
    if len({item for pair in TRAIN+TEST for item in pair}) != 16:
        raise ValueError('Repeated course')
    for group, names in enumerate(TRAIN+TEST):
        split = 'train' if group < len(TRAIN) else 'test'
        times = [(450+group*9, 540+group*9), (1010+group*9, 925+group*9)]
        if group % 2:
            times = [pair[::-1] for pair in times]
        prefix = ''.join(f'{name}原定{grid.flow.clock(a)}开始。{name}改到{grid.flow.clock(b)}的申请已受理。'
                         for name, (a, b) in zip(names, times, strict=True))
        for first in (0, 1):
            for target in (0, 1):
                for own, other in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    outcomes = {names[target]: own, names[1-target]: other}
                    order = [names[first], names[1-first]]
                    text = ''.join(name+'改期结果：'+('成功。' if outcomes[name] else '拒绝。') for name in order)
                    question = prefix+text+'\n根据记录，'+names[target]+'现在几点开始？'
                    yield dict(group=group, split=split, first=first, target=target, own=own, other=other,
                               question=question, earliest=outcomes[order[0]], latest=outcomes[order[1]])


def prepare(tok):
    cases = list(rows())
    prompts = list(study.receipt.prompts(tok, cases, True))
    if len(set(map(tuple, prompts))) != 128 or ui.RIDGE != 0.1 or runner.CAP != 3560*1024**2:
        raise ValueError('Unexpected design or resources')
    for i in range(0, 128, 16):
        grid.pairs.check_pairs(prompts[i:i+16])
    for case, ids in zip(cases, prompts, strict=True):
        text = tok.apply_chat_template([dict(role='user', content=case['question'])],
                                       tokenize=False, add_generation_prompt=True)
        if '</think>' in text or tok.encode(text, add_special_tokens=False) != ids:
            raise ValueError('Unexpected model input')
    modules = (grid, grid.prior, grid.pairs, grid.flow, ui, ridge, runner, runner.loader,
               study, study.receipt, study.receipt.readout, audit)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules), runner.ROOT/'spora/chat_template_text.py']
    return dict(synthetic=True, model=audit.WEIGHT_SHA, layer=LAYER, ridge=ui.RIDGE, rows=cases,
                inputs=study.sha(prompts), code={p.name: audit.sha(p) for p in paths}, batch=1,
                cap=runner.CAP, backbone_updates=0,
                review='Fit only on first four groups. Test both opposite target questions, same outcomes, '
                       'own outcome swaps, irrelevant changes and order swaps. Compare fixed and position '
                       'controls and a separate probe for the other receipt. Ties fail. No tuning.'), prompts


def metrics(cases, predictions):
    if len(cases) != len(predictions) or len(cases) != 64:
        raise ValueError('Expected four held-out grids')
    results = {}
    for row, pred in zip(cases, predictions, strict=True):
        key = tuple(row[k] for k in ('group', 'first', 'target', 'own', 'other'))
        if row['split'] != 'test' or key in results:
            raise ValueError('Duplicate or in-sample case')
        results[key] = pred == row['own']
    mixed = [k for k in results if k[3] != k[4]]
    return dict(correct=sum(results.values()), mixed=sum(results[k] for k in mixed),
                same=sum(v for k, v in results.items() if k[3] == k[4]),
                by_group=[sum(v for k, v in results.items() if k[0] == g) for g in range(4, 8)],
                switch_target=sum(results[g, f, 0, x, y] and results[g, f, 1, y, x]
                                  for g, f, t, x, y in mixed if t == 0),
                own_pairs=sum(v and results[g, f, t, 1, y] for (g, f, t, x, y), v in results.items() if not x),
                other_pairs=sum(v and results[g, f, t, x, 1] for (g, f, t, x, y), v in results.items() if not y),
                order_pairs=sum(v and results[g, 1, t, x, y] for (g, f, t, x, y), v in results.items() if not f))


def evaluate(cases, features):
    if cases != list(rows()) or features.shape != (128, 1536) or not torch.isfinite(features).all():
        raise ValueError('Invalid rows or vectors')
    held = cases[64:]
    scores = {k: metrics(held, [r[k] for r in held]) for k in ('earliest', 'latest', 'other', 'own')}
    scores['fixed'] = metrics(held, [1]*64)
    for label in ('own', 'other'):
        y = torch.tensor([2*r[label]-1 for r in cases[:64]])
        values = ridge.fit_ridge(features[:64], y, features, ui.RIDGE)
        if not torch.isfinite(values).all():
            raise ValueError('Nonfinite scores')
        predictions = [int(v > 0) if v else None for v in values[64:].tolist()]
        # The other-receipt probe is scored against its own target as a control.
        oriented = held if label == 'own' else [dict(r, own=r['other'], other=r['own'], target=1-r['target'])
                                                for r in held]
        scores[label+'_probe'] = dict(**metrics(oriented, predictions),
                                      train=int((values[:64].sign() == y).sum()),
                                      ties=predictions.count(None), scores=values[64:].tolist())
    return scores


@torch.inference_mode()
def capture(model, prompts):
    def read(ids):
        tokens = torch.tensor([ids], device='cuda')
        states = model.model(input_ids=tokens, output_hidden_states=True, use_cache=False).hidden_states
        return states[LAYER][0, -1].float().cpu()

    vectors = torch.stack([read(ids) for ids in prompts])
    if not torch.equal(vectors[0], read(prompts[0])):
        raise ValueError('Repeated input changed')
    return vectors


def run(root, collect=None, verify=None):
    start = time.perf_counter()
    tok = grid.prior.setup()
    plan, prompts = prepare(tok)
    path, output, vectors = root/'plan.json', root/'result.json', root/'vectors.pt'
    if not collect and not verify:
        root.mkdir(exist_ok=False)
        study.save(path, plan)
        print('Plan', audit.sha(path))
        return
    saved = audit.pinned_json(output, verify) if verify else None
    pin = collect or saved['protocol']['plan']
    protocol = runner.manifest(pin)
    if plan != audit.pinned_json(path, pin) or (saved and protocol != saved['protocol']):
        raise ValueError('Changed plan or protocol')
    if collect:
        if set(root.iterdir()) != {path}:
            raise FileExistsError('Fresh plan required')
        features = capture(runner.load_model(), prompts)
        with vectors.open('xb') as stream:
            torch.save(features, stream)
    else:
        if audit.sha(vectors) != saved['vectors']:
            raise ValueError('Changed feature file')
        features = torch.load(vectors, weights_only=True, map_location='cpu')
    scores = evaluate(plan['rows'], features)
    peak = saved['peak'] if saved else torch.cuda.max_memory_allocated()
    audit.check_files()
    if not 0 < peak <= runner.CAP or prepare(tok)[0] != plan or audit.sha(path) != pin:
        raise ValueError('Source or budget changed')
    if collect:
        study.save(output, dict(protocol=protocol, vectors=audit.sha(vectors), results=scores,
                                peak=peak, seconds=time.perf_counter()-start))
        print('Result', audit.sha(output))
    elif saved['results'] != scores:
        raise ValueError('Changed readout scores')
    for mode, values in scores.items():
        print(mode, {k: v for k, v in values.items() if k != 'scores'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--collect')
    mode.add_argument('--verify')
    run(**vars(parser.parse_args()))
