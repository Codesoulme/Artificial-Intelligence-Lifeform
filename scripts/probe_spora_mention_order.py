"""Can a fixed DeepSeek readout identify the requested mention across polarity changes?"""
import argparse
from pathlib import Path
import time

from scripts import probe_spora_terminal_binding as base
from spora import research_ui_action_memory as memory

torch, audit, study, runner = base.torch, base.audit, base.study, base.runner
GROUPS = (('合唱排练', '编织体验营'), ('剪纸展', '篆刻展'), ('民谣专场', '曲谱研讨会'), ('纸艺班', '皮艺班'),
          ('插画沙龙', '绳结分享会'), ('手作集', '花灯集'), ('电影放映', '胶片交流会'), ('印染班', '竹编班'))
FORMS = (
    ('我问的是{}，不是{}。几点开始？', '我问的不是{}，是{}。几点开始？'),
    ('我想查{}，不想查{}。什么时候开始？', '我不想查{}，想查{}。什么时候开始？'),
    ('{}那场我要去，{}那场我不去。我要去的那场几点开场？',
     '{}那场我不去，{}那场我要去。我要去的那场几点开场？'),
    ('{}那场我要去，{}那场我不去。我不去的那场几点开场？',
     '{}那场我不去，{}那场我要去。我不去的那场几点开场？'),
)


def rows():
    for group, names in enumerate(GROUPS):
        for form, alternatives in enumerate(FORMS):
            for reverse in (0, 1):
                pair = names[::-1] if reverse else names
                for polarity, template in enumerate(alternatives):
                    yield dict(group=group, form=form, reverse=reverse, polarity=polarity,
                               names=list(pair), question=template.format(*pair),
                               target=polarity ^ int(form == 3), fit=group < 4 and form < 2)


def prepare(tok):
    cases = list(rows())
    prompts = list(study.receipt.prompts(tok, cases, True))
    if (len(set(map(tuple, prompts))) != 128 or len({n for pair in GROUPS for n in pair}) != 16
            or base.LAYER != 21 or base.ui.RIDGE != 0.1 or runner.CAP != 3560*1024**2):
        raise ValueError('Unexpected design')
    for row, ids in zip(cases, prompts, strict=True):
        prompt = tok.apply_chat_template([dict(role='user', content=row['question'])],
                                         tokenize=False, add_generation_prompt=True)
        if '</think>' in prompt or tok.encode(prompt, add_special_tokens=False) != ids:
            raise ValueError('Input mismatch')
    modules = (base, base.grid.prior, base.ui, base.ridge, runner, runner.loader, study, study.receipt,
               audit, memory)
    files = [Path(__file__), *(Path(m.__file__) for m in modules), runner.ROOT/'spora/chat_template_text.py']
    return dict(rows=cases, code={p.name: audit.sha(p) for p in files}, inputs=study.sha(prompts),
                model=audit.WEIGHT_SHA, cap=runner.CAP, layer=base.LAYER, ridge=base.ui.RIDGE,
                synthetic=True, updates=0, batch=1,
                review='Fit first vs second mention on groups 0-3 forms 0-1 only. Evaluate groups 4-7. '
                       'Require more correct and more paired polarity flips than first/last and lexical '
                       'in every form, plus >8/16 correct final-question flips. No tuning.'), prompts


def lexical(row):
    catalog = row['names']
    examples = {i: [(n, n)] for i, n in enumerate(catalog)}
    hit = memory.ActionMemory(catalog, examples, (0, 1)).recall(row['question'], 'lexical')
    return catalog.index(hit.label) if hit else None


def metrics(held, predictions):
    if held != list(rows())[64:]:
        raise ValueError('Expected disjoint evaluation groups')
    ok = {(r['group'], r['form'], r['reverse'], r['polarity']): p == r['target']
          for r, p in zip(held, predictions, strict=True)}
    forms = []
    for form in range(4):
        subset = {(g, r, p): v for (g, f, r, p), v in ok.items() if f == form}
        forms.append(dict(correct=sum(subset.values()),
                          polarity=sum(v and subset[g, r, 1] for (g, r, p), v in subset.items() if not p),
                          swap=sum(v and subset[g, 1, 1-p] for (g, r, p), v in subset.items() if not r),
                          equal_length=sum(v for (g, r, p), v in subset.items() if g % 2)))
    return dict(forms=forms, question_flip=sum(v and ok[g, 3, r, p]
                                                for (g, f, r, p), v in ok.items() if f == 2))


def evaluate(cases, vectors):
    if cases != list(rows()) or vectors.shape != (128, 1536) or not torch.isfinite(vectors).all():
        raise ValueError('Bad input')
    train = [i for i, row in enumerate(cases) if row['fit']]
    labels = torch.tensor([2*cases[i]['target']-1 for i in train])
    scores = base.ridge.fit_ridge(vectors[train], labels, vectors, base.ui.RIDGE)
    if not torch.isfinite(scores).all():
        raise ValueError('Invalid scores')
    held = cases[64:]
    predictions = [int(s > 0) if s else None for s in scores[64:].tolist()]
    controls = dict(first=metrics(held, [0]*64), last=metrics(held, [1]*64),
                    lexical=metrics(held, list(map(lexical, held))))
    probe = metrics(held, predictions)
    passed = probe['question_flip'] > 8 and all(
        probe['forms'][i][k] > control['forms'][i][k]
        for control in controls.values() for i in range(4) for k in ('correct', 'polarity'))
    return dict(controls=controls, probe=probe, train=int((scores[train].sign() == labels).sum()),
                passed=passed, scores=scores.tolist())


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
    protocol = runner.manifest(pin)
    if plan != audit.pinned_json(path, pin) or (saved and protocol != saved['protocol']):
        raise ValueError('Plan drift')
    if collect:
        if set(root.iterdir()) != {path}:
            raise FileExistsError('Fresh plan required')
        features = base.capture(runner.load_model(), prompts)
        with vectors.open('xb') as stream:
            torch.save(features, stream)
    else:
        if audit.sha(vectors) != saved['vectors']:
            raise ValueError('Changed feature file')
        features = torch.load(vectors, map_location='cpu', weights_only=True)
    results = evaluate(plan['rows'], features)
    peak = saved['peak'] if saved else torch.cuda.max_memory_allocated()
    audit.check_files()
    if not 0 < peak <= runner.CAP or prepare(tok)[0] != plan or audit.sha(path) != pin:
        raise ValueError('Budget or source drift')
    if collect:
        study.save(output, dict(protocol=protocol, vectors=audit.sha(vectors), results=results,
                                peak=peak, seconds=time.perf_counter()-started))
        print('Result', audit.sha(output))
    elif results != saved['results']:
        raise ValueError('Replay diverged')
    print({k: v for k, v in results.items() if k != 'scores'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--collect')
    mode.add_argument('--verify')
    run(**vars(parser.parse_args()))
