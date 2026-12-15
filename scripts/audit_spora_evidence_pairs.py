"""Cross one relevant and one irrelevant fact in frozen, unprompted-format answers."""
import argparse
from itertools import product
from pathlib import Path
import time


CASES = (
    ('甲库', '乙库', '纸箱', '个', 13, (24, 28), (51, 59), (37, 41)),
    ('东站', '西站', '车票', '张', 22, (36, 31), (67, 63), (58, 53)),
    ('南校', '北校', '画板', '块', 17, (25, 29), (54, 58), (42, 46)),
    ('一组', '二组', '贺卡', '张', 21, (38, 33), (65, 62), (59, 54)),
)


def rows():
    for i, (place, other, item, unit, fixed, relevant, distractor, expected) in enumerate(CASES):
        for key, nuisance in product(range(2), repeat=2):
            a, b, c = fixed, relevant[key], distractor[nuisance]
            if a + b != expected[key]:
                raise ValueError('Control disagrees with hand-written sum')
            facts = [f'{place}上午收到了{a}{unit}{item}。', f'{place}下午收到了{b}{unit}{item}。']
            facts.insert(i % 3, f'{other}上午收到了{c}{unit}{item}。')
            yield dict(case=i, key=key, nuisance=nuisance, fixed=a, relevant=b, distractor=c,
                       expected=expected[key], question=''.join(facts) +
                       f'\n{place}上午和下午合计收到了多少{unit}{item}？你是怎么算的？')


def check_pairs(prompts):
    if len(prompts) != 16 or len(set(map(tuple, prompts))) != 16:
        raise ValueError('Expected sixteen distinct inputs')
    for start in range(0, 16, 4):
        base, noise, key, both = prompts[start:start+4]
        changed = lambda row: {i for i, (a, b) in enumerate(zip(base, row, strict=True)) if a != b}
        n, k = changed(noise), changed(key)
        if len(n) != 1 or len(k) != 1 or n & k or changed(both) != n | k:
            raise ValueError('Expected disjoint one-token interventions')
        if any(both[i] != (noise if i in n else key)[i] for i in n | k):
            raise ValueError('Unexpected interaction in input')


def run(root, generate=None, verify=None):
    from scripts import run_spora_receipt_streamed as runner
    study, audit, torch = runner.study, runner.audit, runner.torch
    started = time.perf_counter()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(
        audit.MODEL, local_files_only=True, trust_remote_code=False)
    cases = list(rows())
    prompts = list(study.receipt.prompts(tok, cases, True))
    check_pairs(prompts)
    modules = (runner, runner.loader, study, study.worlds, study.context, study.receipt,
               study.receipt.readout, audit)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules),
             Path(__file__).resolve().parents[1] / 'spora/chat_template_text.py']
    plan = dict(synthetic=True, weights=runner.loader.WEIGHT_SHA, rows=cases, batch=8,
                prompts=[study.sha(p) for p in prompts], budget=study.context.LIMIT,
                sources={p.name: audit.sha(p) for p in paths},
                scoring='Complete final number and explicit correct addition separately. '
                        'Native reasoning: explicit addition before close separately. '
                        'Record contrary operands, missing steps and truncation. '
                        'Count both correct under key changes, stable correct under irrelevant changes, '
                        'and all four per case. No resampling. No causal claim from co-variation.')
    path, result = root / 'plan.json', root / 'result.json'
    if not generate and not verify:
        root.mkdir(exist_ok=False)
        study.save(path, plan)
        print('Plan', audit.sha(path))
        return
    saved = audit.pinned_json(result, verify) if verify else None
    pin = generate or saved['protocol']['plan']
    protocol = runner.manifest(pin)
    if audit.pinned_json(path, pin) != plan or (saved and saved['protocol'] != protocol):
        raise ValueError('Changed plan or protocol')
    reference, expected = runner.reference(tok)
    if generate:
        if set(root.iterdir()) != {path}:
            raise FileExistsError('Fresh plan required')
        model = runner.load_model()
    files, summary = {}, {}
    with torch.inference_mode():
        for name, batch in [('reference', reference), ('a', prompts[:8]), ('b', prompts[8:])]:
            out = root / (name + '.json')
            data = (audit.pinned_json(out, saved['files'][name]) if saved
                    else runner.decode(model, tok, batch))
            summary[name] = study.verify_batch(tok, batch, data)
            if name == 'reference' and data['sequences'] != expected:
                raise ValueError('Reference mismatch')
            if generate:
                study.save(out, data)
            files[name] = audit.sha(out)
            print(name, files[name], flush=True)
    audit.check_files()
    if audit.sha(path) != pin or any(audit.sha(p) != plan['sources'][p.name] for p in paths):
        raise ValueError('Changed sources')
    if saved:
        if saved['files'] != files or saved['summary'] != summary:
            raise ValueError('Changed batch or summary')
        print('Verified')
        return
    study.save(result, dict(protocol=protocol, files=files, summary=summary,
                            seconds=time.perf_counter()-started, peak=torch.cuda.max_memory_allocated()))
    print('Result', audit.sha(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--generate')
    mode.add_argument('--verify')
    run(**vars(parser.parse_args()))
