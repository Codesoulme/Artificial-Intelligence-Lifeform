"""Post-hoc sequence likelihoods on sealed completion inputs, without generation."""
import argparse
from itertools import product
import math
from pathlib import Path
from statistics import median

from scripts import probe_spora_role_completion as base

audit, torch, study = base.audit, base.torch, base.study
ROOT = base.runner.ROOT/'runs/research/spora-role-completion-v1-20261216'
PIN = '422276d7c713247589a41228dc3242fc3cbaf1a8b6878fce89633d53509e8205'
WORDS = ('甲', '乙', '未注明')


def prepare(tok):
    saved = audit.pinned_json(ROOT/'result.json', PIN)
    source = audit.pinned_json(ROOT/'plan.json', saved['plan'])
    files = [Path(m.__file__) for m in (base, base.runner, base.runner.loader, study, audit)]
    if (source['files'] != {p.name: audit.sha(p) for p in files} or source['model'] != base.runner.loader.WEIGHT_SHA
            or source['inputs'] != [tok.encode(t, add_special_tokens=False) for _, t, _ in base.cases()]):
        raise ValueError('Changed parent')
    suffixes = [tok.encode(w+'。', add_special_tokens=False) for w in WORDS]
    if len({s[0] for s in suffixes}) != 3 or len(suffixes[0]) != len(suffixes[1]):
        raise ValueError('Invalid continuation tokens')
    for (_, text, _), ids in zip(base.cases(), source['inputs'], strict=True):
        for word, suffix in zip(WORDS, suffixes, strict=True):
            if tok.decode(ids+suffix) != text+word+'。':
                raise ValueError('Unexpected suffix boundary')
    return dict(script=audit.sha(Path(__file__)), parent=PIN, suffixes=suffixes,
                synthetic=True, publishable=False), source['inputs'], saved['sequences']


@torch.inference_mode()
def measure(model, ids, suffixes):
    logs, first = [], []
    for suffix in suffixes:
        full = torch.tensor([ids+suffix[:-1]], device='cuda')
        out = model(input_ids=full, use_cache=False, logits_to_keep=len(suffix))
        logits = out.logits[0].float()
        first.append(int(logits[0].argmax()))
        probs = logits.log_softmax(-1)
        logs.append(probs[range(len(suffix)), suffix].tolist())
    return dict(logs=logs, first=first)


def summarize(rows, suffixes, sequences):
    decisions, margins, masses = [], {}, []
    first_match = 0
    for (key, _, _), row, seq in zip(base.cases(), rows, sequences, strict=True):
        scores = []
        for tokens, values in zip(suffixes, row['logs'], strict=True):
            if len(values) != len(tokens) or not all(math.isfinite(x) and x <= 0 for x in values):
                raise ValueError('Invalid log probabilities')
            scores.append(sum(values))
        if len(row['first']) != len(WORDS):
            raise ValueError('Missing first-token control')
        first_match += int(all(v == seq[0] for v in row['first']))
        masses.append(sum(math.exp(x) for x in scores))
        if masses[-1] > 1.00001:
            raise ValueError('Invalid joint mass')
        decisions.append(WORDS[scores.index(max(scores))] if scores.count(max(scores)) == 1 else 'other')
        margins[key] = scores[0]-scores[1]
    summary = base.summarize(decisions)
    for mode, words in [('direct', ('甲', '乙')), ('relative', ('前者', '后者'))]:
        # Contrast the change from switching the target with the change from switching the distractor.
        target, nuisance = [], []
        for scene, names in product(range(len(base.SCENES)), ('甲乙', '乙甲')):
            a, b = words[::-1] if mode == 'relative' and names == '乙甲' else words
            for d in '甲乙':
                target.append(margins[scene,names,a,d]-margins[scene,names,b,d])
            for w in words:
                nuisance.append(margins[scene,names,w,'甲']-margins[scene,names,w,'乙'])
        summary[mode].update(target_positive=sum(v > 0 for v in target), target_median=median(target),
                             nuisance_abs_median=median(map(abs, nuisance)), deltas=target, nuisance=nuisance)
    return dict(summary=summary, first_match=first_match, median_mass=median(masses), decisions=decisions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--verify')
    args = parser.parse_args()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    plan, inputs, sequences = prepare(tok)
    if args.verify:
        old = audit.pinned_json(args.path, args.verify)
        rows, peak = old['rows'], old['peak']
    else:
        if args.path.exists():
            raise FileExistsError(args.path)
        model = base.runner.load_model()
        rows = [measure(model, ids, plan['suffixes']) for ids in inputs]
        peak = torch.cuda.max_memory_allocated()
    if not 0 < peak <= base.runner.CAP or prepare(tok)[0] != plan:
        raise ValueError('Budget or source mismatch')
    report = summarize(rows, plan['suffixes'], sequences)
    result = dict(plan=plan, rows=rows, peak=peak, report=report)
    if args.verify:
        if result != old:
            raise ValueError('Different scores')
    else:
        study.save(args.path, result)
    print(audit.sha(args.path), peak, report)


if __name__ == '__main__':
    main()
