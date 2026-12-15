"""Replay a growing transition model and compare each update with an independent solve."""

import argparse
import json
from pathlib import Path

import torch

from scripts import audit_spora_ui_transition_learning as study
from spora import research_transition_bank as bank


def compare(model, x):
    if not model.sources:
        if model.score(x) is not None or model.coefficients.numel():
            raise ValueError('Empty bank made a decision')
        return 0.
    keys = model.keys
    system = keys @ keys.T + model.ridge * torch.eye(len(keys), dtype=keys.dtype)
    weights = torch.linalg.solve(system, model.targets)
    reference = torch.nn.functional.normalize(x.double(), dim=1) @ keys.T @ weights
    actual = model.score(x)
    if not torch.allclose(actual, reference, rtol=1e-8, atol=1e-9) or not torch.equal(
            torch.sign(actual), torch.sign(reference)):
        raise ValueError('Incremental prediction mismatch')
    return float((actual - reference).abs().max())


def examples(folder, rows, observed, lookup):
    directory = folder / 'confirmed'
    report = json.loads((directory / 'report.json').read_bytes())
    grouped = {}
    for i, (r, code) in enumerate(zip(rows, observed, strict=True)):
        text = study.inputs(r)
        slots = grouped.setdefault(text, {})
        slot = r['codes'].index(r['previous'])
        if slot in slots:
            raise ValueError('Duplicate history')
        signature = report['records'][f'confirmed-{i}']['signature']
        slots[slot] = (signature['receipt_id'], 1 if code == r['codes'][0] else -1)
    # Interleave catalogs and absolute/relative requests without consulting test performance.
    streams = [list(grouped)[i:i+12] for i in range(0, len(grouped), 12)]
    for texts in zip(*streams, strict=True):
        for text in texts:
            slots = grouped[text]
            if set(slots) != {0, 1}:
                raise ValueError('Incomplete history')
            yield (slots[0][0], slots[1][0]), lookup[text], (slots[0][1], slots[1][1])


def predict(model, rows, x, roots):
    scores = model.score(x)
    if scores is None:
        return [None] * len(rows)
    choices = []
    for r, score in zip(rows, scores, strict=True):
        effects = [study.audit.ui.CATALOG[c][2] for c in r['codes']]
        prior = roots[r['previous']].effect
        value = score[effects.index(prior)]
        choices.append(r['codes'][0] if value > 0 else r['codes'][1] if value < 0 else None)
    return choices


def run(folder, verify):
    study.evaluate(folder, verify=True)
    roots, _, _ = study.audit.load_roots(folder)
    parts = study.groups()
    rows = parts['practice']
    observed = study.labels(folder, rows)
    data = torch.load(folder / 'transitions.pt', map_location='cpu', weights_only=True)
    lookup = dict(zip(data['texts'], data['features'], strict=True))
    features = {k: torch.stack([lookup[study.inputs(r)] for r in batch]) for k, batch in parts.items()}
    inputs = torch.cat(list(features.values()))
    items = list(examples(folder, rows, observed, lookup))
    model = bank.TransitionBank.empty(inputs.shape[1])
    if len(items) != 48:
        raise ValueError('Unexpected experience count')
    out = folder / 'bank'
    if not verify:
        out.mkdir(exist_ok=False)
    metrics = {}
    errors = []
    for n, item in enumerate(items, 1):
        model = model.append(*item)
        errors.append(compare(model, inputs))
        if n not in (8, 16, 32, 48):
            continue
        path = out / f'checkpoint-{n}.pt'
        if not verify:
            torch.save(vars(model), path)
        saved = bank.TransitionBank(**torch.load(path, weights_only=True, map_location='cpu'))
        for field, value in vars(model).items():
            other = getattr(saved, field)
            if isinstance(value, torch.Tensor):
                if other.dtype != value.dtype or not torch.equal(value, other):
                    raise ValueError('Different checkpoint tensor')
            elif value != other:
                raise ValueError('Different checkpoint metadata')
        model = saved
        scores = {}
        for split, batch in parts.items():
            choices = predict(model, batch, features[split], roots)
            scores[split] = study.audit.summarize(batch, choices)
        metrics[str(n)] = dict(scores=scores, coefficients=model.coefficients.numel(),
                               bytes=path.stat().st_size, sha256=study.digest(path))
        print(n, path.stat().st_size, scores['held'])

    # Controlled exclusions, not signed user withdrawals.
    partial = model.without([items[0][0][0]])
    rebuilt = bank.TransitionBank.empty(inputs.shape[1])
    for item in items[1:]:
        rebuilt = rebuilt.append(*item)
    if (partial.sources != rebuilt.sources or not torch.allclose(partial.score(inputs), rebuilt.score(inputs),
                                                                atol=1e-9, rtol=1e-8)):
        raise ValueError('Excluded pair still affects predictions')
    errors.append(compare(partial, inputs))
    empty = model.without([s for pair in model.sources for s in pair])
    compare(empty, inputs)
    result = dict(format='spora-ui-transition-bank-v1', synthetic=True, metrics=metrics,
                  max_error=max(errors), remaining=[len(partial.sources), len(empty.sources)],
                  scripts={Path(f).name: study.digest(Path(f)) for f in (__file__, bank.__file__)},
                  source=study.digest(folder / 'learning' / 'learning.json'))
    path = out / 'result.json'
    if verify:
        if json.loads(path.read_bytes()) != result:
            raise ValueError('Bank replay mismatch')
    else:
        path.write_bytes(study.audit.demo.canonical_payload(result))
    print('Maximum difference', max(errors))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.folder, args.verify)
