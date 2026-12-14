"""Compare readouts on the same values with opposing, insufficient or absent evidence."""

import argparse
from datetime import date
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_dated_transfer as dated
from scripts.run_spora_revision_pairs import read, save, file_sha256
from spora import research_context_evidence as probe
from spora.language_training import atomic_save
import torch
from torch.nn import functional as F


source = dated.source
DEV = ROOT / 'data/spora-context-development-v1.json'
TEST = ROOT / 'data/spora-context-transfer-v1.json'
START, EARLY, LATE = (date(2025, 7, d) for d in (2, 4, 9))


def bind():
    return {k: file_sha256(p) for k, p in dict(script=__file__, module=probe.__file__,
        dev=DEV, upstream=dated.__file__, extractor=source.__file__,
        timeline=ROOT / 'spora/research_version_timeline.py', prior=dated.DEV / 'result.json').items()}


def validate(groups, used, people):
    for cases in groups.values():
        if len(cases) != 8 or any(sum(c[1] == field for c in cases) != 4 for field in probe.FIELDS):
            raise ValueError('Expected a balanced batch')
        for name, field, a, b, notes in cases:
            if (name in people or a == b or {a, b} & used or set(notes) != set(probe.LABELS)
                    or len(set(notes.values())) != 3 or field not in probe.FIELDS
                    or not all(isinstance(s, str) and s.strip() for s in (name, a, b, *notes.values()))):
                raise ValueError(f'Repeated or incomplete group: {name}, {used.intersection((a, b))}')
            people.add(name)
            used.update((a, b))


def batches(training, episodes):
    dev = read(DEV)
    if set(dev) != {'development'}:
        raise ValueError('Only development cases may update the head')
    validate(dev, set(), set())
    if training:
        return dev
    groups = read(TEST)
    if set(groups) != {'alpha', 'beta'}:
        raise ValueError('Expected two transfer batches')
    old, other = dated.audit.scope.partitions()
    used = {v for partition in (old, other) for group in partition.values()
            for _, a, b, _ in group for v in (a, b)}
    used.update(v for _, _, a, b, _ in source.probe.signal.cases() for v in (a, b))
    people = set(source.ANCHOR_NAMES)
    for n, _, values, _ in episodes:
        people.add(n)
        used.update(values)
    prior = read(source.prior.DATA)
    for rows in (dev['development'], prior['alpha'], prior['beta']):
        for n, _, *values in rows:
            people.add(n)
            used.update(v for v in values if isinstance(v, str))
    validate(groups, used, people)
    return groups


@torch.inference_mode()
def capture(chat, projection, scope, evidence, style):
    from scripts.deepseek_addressed_read import closed_think_inputs
    states, logits = [], []
    for question, order in probe.questions(scope, evidence, style):
        tokens = closed_think_inputs(chat.tokenizer, question, chat.base.device)
        h = chat.base.model(**tokens, use_cache=False).last_hidden_state[0, -1].float()
        states.append(F.normalize(h, dim=0).cpu())
        logits.append((projection @ h)[[order.index(i) for i in range(3)]].cpu())
    return F.normalize(torch.stack(states).mean(0), dim=0), torch.stack(logits).mean(0)


def acquire(root, groups, inputs):
    root.mkdir(exist_ok=False)
    profile, chat = source.isolate(root)
    codes = [chat.tokenizer.encode(c, add_special_tokens=False) for c in 'ABC']
    if any(len(c) != 1 for c in codes) or len({c[0] for c in codes}) != 3:
        raise ValueError('Need three distinct single-token choices')
    weight = chat.base.lm_head.weight
    projection = weight[[c[0] for c in codes]].detach().float().to(chat.base.device)
    start = time.perf_counter()
    records = {}
    for group, cases in groups.items():
        style = int(group == 'beta')
        records[group] = []
        for name, field, a, b, notes in cases:
            scope = name, field, a, b
            row = {s: source.feature(chat, s, *scope) for s in ('000', 'values')}
            row['blank'] = capture(chat, projection, scope, (), style)
            for text in sorted(notes.values()):
                stream = [probe.Note(scope, START, LATE, text)]
                if probe.visible(scope, stream, as_of=START, known_by=EARLY):
                    raise ValueError('Leaked future evidence')
                evidence = probe.visible(scope, stream, as_of=START, known_by=LATE)
                row[text] = capture(chat, projection, scope, evidence, style)
            records[group].append(row)
        print(group, 'encoded', len(cases), 'groups', flush=True)
    source.check_isolation(profile, chat)
    if bind() != inputs['protocol'] or ('test' in inputs and file_sha256(TEST) != inputs['test']):
        raise ValueError('Acquisition protocol changed')
    path = root / 'states.pt'
    atomic_save(records, path)
    save(root / 'features.json', dict(inputs=inputs, states=file_sha256(path), seconds=time.perf_counter()-start,
         peak_gpu_bytes=torch.cuda.max_memory_allocated(), synthetic=True, publishable=False))


def load(root, inputs):
    manifest = read(root / 'features.json')
    path = root / 'states.pt'
    if manifest['inputs'] != inputs or manifest['states'] != file_sha256(path):
        raise ValueError('Source or features changed')
    return torch.load(path, map_location='cpu', weights_only=True)


def train_head(cases, records):
    vectors, labels = [], []
    for (*_, notes), row in zip(cases, records, strict=True):
        for label, text in notes.items():
            vectors.append(probe.shift(row[text][0], row['blank'][0]))
            labels.append(label)
    return probe.fit(torch.stack(vectors), labels)


def evaluate(cases, records, head, heads, packet, model):
    rows = [(field, a, b, None) for _, field, a, b, _ in cases]
    features = {s: source.validate(torch.stack([r[s] for r in records]), len(rows)) for s in ('000', 'values')}
    old = dated.factors.evaluate(rows, features['000'], '000', model, heads, packet)
    old['values'] = dated.audit.scope.predict(rows, features['values'], model['refit']['values'], {})
    fixed = {k: dated.factors.decisions(old[k]) for k in ('parent', 'precedent', 'values')}
    out = {k: [] for k in (*fixed, 'native', 'nearest', 'learned')}
    for i, ((*_, notes), r) in enumerate(zip(cases, records, strict=True)):
        blank = r['blank'][0]
        predictions = {text: probe.predict(head, probe.shift(r[text][0], blank), r[text][1])
                       for text in sorted(notes.values())}
        for arm in out:
            out[arm].append({k: fixed[arm][i] if arm in fixed else predictions[t][arm] for k,t in notes.items()})
    return {k: probe.metrics(v) for k,v in out.items()}, out


def run(root, stage, dev):
    binding, episodes, heads, packet, model = dated.setup()
    inputs = dict(protocol=bind(), upstream=binding)
    groups = batches(dev is None, episodes)
    if dev is not None:
        trained = read(dev / 'result.json')
        if (trained['features'] != file_sha256(dev / 'features.json') or
                trained['head'] != file_sha256(dev / 'head.pt')):
            raise ValueError('Changed development artifacts')
        reference = load(dev, inputs)['development']
        head = dated.audit.load(dev / 'head.pt')
        expected = train_head(read(DEV)['development'], reference)
        if any(not torch.equal(head[k], v) for k,v in expected.items()):
            raise ValueError('Head does not reproduce from development data')
        inputs.update(test=file_sha256(TEST), parent=file_sha256(dev / 'result.json'))
    if stage == 'encode':
        acquire(root, groups, inputs)
        return
    records = load(root, inputs)
    if dev is None:
        head = train_head(groups['development'], records['development'])
        atomic_save(head, root / 'head.pt')
    scores, predictions = {}, {}
    for g, cases in groups.items():
        scores[g], predictions[g] = evaluate(cases, records[g], head, heads, packet, model)
        print(g, scores[g], flush=True)
    save(root / 'predictions.json', predictions)
    save(root / 'result.json', dict(scores=scores, head=file_sha256((dev or root) / 'head.pt'),
         features=file_sha256(root / 'features.json'), predictions=file_sha256(root / 'predictions.json'),
         synthetic=True, training=dev is None, publishable=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('stage', choices=('encode', 'verify'))
    parser.add_argument('--dev', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.root.resolve(), args.stage, args.dev)
