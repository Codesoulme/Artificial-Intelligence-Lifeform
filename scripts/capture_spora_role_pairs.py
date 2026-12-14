"""Capture controlled layout/question pairs and synthetic teaching views on frozen DeepSeek."""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import capture_spora_role_stability as previous

prior, receipt, audit, torch = previous.prior, previous.receipt, previous.audit, previous.torch
save = receipt.readout.short.save
SCENES = {
    'first': [('小唐', '水桶', '只', '38'), ('小周', '口琴', '把', '71'),
              ('小杨', '胶水', '瓶', '56'), ('小赵', '雨靴', '双', '82')],
    'second': [('小田', '彩纸', '张', '91'), ('小冯', '墨盒', '个', '35'),
               ('小倪', '毛毯', '条', '68'), ('小沈', '铅笔', '支', '42')],
}
VIEWS = ('sentence_change', 'sentence_compare', 'table_change', 'table_compare')


def views(person, item, pair, form, reverse=False):
    facts = list(zip(receipt.WHEN, pair, strict=True))
    if reverse:
        facts.reverse()
    sentence = ''.join(f'{d}{person}领用的{item}'+form.format(n)+'。' for d, n in facts)
    table = '日期 | 领用人 | 物品 | 记录\n'+''.join(
        f'{d} | {person} | {item} | '+form.format(n)+'\n' for d, n in facts)
    change = f'据此，{person}今天领用的{item}数量比昨天有什么变化？'
    compare = f'{person}昨天和今天领用的{item}，哪天数量更多？'
    return [layout+question for layout in (sentence, table) for question in (change, compare)]


def cases(old):
    training, tests = [], []
    examples = [r for r in old if r['group'] in ('alpha', 'beta')]
    for group in ('alpha', 'beta'):
        for person, item, *forms, pair in prior.study.SCENES[group]:
            for form in forms:
                texts = views(person, item, pair, form)
                if texts[0] != examples[len(training)//3]['question']:
                    raise ValueError('Teaching example drift')
                training.extend(dict(source=texts[0], question=t, view=v)
                                for t, v in zip(texts[1:], VIEWS[1:], strict=True))
    for group, scenes in SCENES.items():
        for person, item, unit, digits in scenes:
            forms = (('货品编号为{}', '实领{}'+unit, '某栏为{}') if group == 'first' else
                     ('款式代码是{}', '领取总量为{}'+unit, '未注明列名的数字是{}'))
            for pair in (digits, digits[::-1], digits[0]*2):
                for reverse in (False, True):
                    for label, form in enumerate(forms):
                        texts = views(person, item, pair, form, reverse)
                        tests.extend(dict(group=group, person=person, item=item, pair=pair, reverse=reverse,
                                          label=label, question=t, view=v)
                                     for t, v in zip(texts, VIEWS, strict=True))
    return training, tests


def plan(tok, old):
    training, tests = cases(old)
    inputs = list(receipt.prompts(tok, old+tests+training, True))
    if (len(training) != 36 or len(tests) != 576 or len(set(map(tuple, inputs))) != len(inputs)
            or max(map(len, inputs)) > 96):
        raise ValueError('Invalid or repeated pair')
    sources = [Path(__file__), Path(previous.__file__), Path(prior.__file__),
               Path(previous.stream.__file__), Path(previous.stream.loader.__file__)]
    return dict(synthetic=True, publishable=False, training=training, tests=tests, parent=prior.prior.PIN,
                model=audit.WEIGHT_SHA, inputs=audit.digest(audit.canonical(inputs).encode('utf-8')),
                sources={p.name: audit.digest(p.read_bytes().replace(b'\r\n', b'\n')) for p in sources}), inputs


def tokenizer():
    return audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)


def load(root, pin, old, vectors):
    report = audit.pinned_json(root/'features.json', pin)
    manifest = audit.pinned_json(root/'plan.json', report['plan'])
    path = root/'features.pt'
    if manifest != plan(tokenizer(), old)[0] or audit.sha(path) != report['features']:
        raise ValueError('Feature binding drift')
    features = torch.load(path, weights_only=True, map_location='cpu')
    n = len(old)+len(manifest['tests'])
    if (features.shape != (n+len(manifest['training']), vectors.shape[1]) or features.dtype != torch.float32
            or not torch.equal(features[:len(old)], vectors)
            or not torch.allclose(features.norm(dim=1), torch.ones(len(features)), atol=1e-5)):
        raise ValueError('Invalid reference or feature matrix')
    return manifest, features[n:], features[len(old):n]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    started = time.perf_counter()
    audit.check_files()
    old, vectors, _ = prior.restore()
    tok = tokenizer()
    manifest, inputs = plan(tok, old)
    args.root.mkdir(exist_ok=False)
    spec, path, report = (args.root/name for name in ('plan.json', 'features.pt', 'features.json'))
    save(spec, manifest)
    pin = audit.sha(spec)
    print('plan', pin, 'inputs', len(inputs), flush=True)
    features = previous.capture(tok, inputs)
    audit.check_files()
    if not torch.equal(vectors, features[:len(old)]) or audit.sha(spec) != pin or manifest != plan(tok, old)[0]:
        raise ValueError('Feature or source drift')
    torch.save(features, path)
    save(report, dict(plan=pin, features=audit.sha(path), seconds=time.perf_counter()-started,
                      peak=torch.cuda.max_memory_allocated()))
    print('features', audit.sha(report))


if __name__ == '__main__':
    main()
