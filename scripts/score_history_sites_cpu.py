"""Check two CPU-only first-step archives; never substitute them for CUDA runs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from scripts import history_site_ablation as sites
from scripts import history_sites_cpu as cpu


def verify_rows(rows, cases, prompts, score, boundary):
    if set(rows) != set(sites.MASKS) or any(len(group) != len(cases) for group in rows.values()):
        raise ValueError('Incomplete CPU observations')
    no_memory = {}
    for i, case in enumerate(cases):
        question = case['question']
        ref = dict(rows['both'][i], expected=case['expected'])
        if ref['prompt'] != prompts[question] or len(ref['sites']) != 2:
            raise ValueError('Wrong question or missing readers')
        # Off must reproduce the same distribution across all histories for this question.
        off = no_memory.setdefault(question, dict(rows['off'][i], sites=[], prediction=None))
        for mask, group in rows.items():
            trace = group[i]
            if (trace['steps'] != 1 or len(trace['tokens']) != 1
                    or type(trace['tokens'][0]) is not int or not 0 <= trace['tokens'][0] < 151936):
                raise ValueError('Expected one valid token')
            sites.check_trace(mask, trace, ref, off)
            score.verify_boundary(trace, boundary)
            base = group[i - i % 2]
            tv = trace['first_tv']
            delta = abs(trace['boundary']['probability'] - base['boundary']['probability'])
            if (type(tv) is not float or not 0 <= tv <= 1 or delta > tv + 1e-12
                    or (trace['logits'] == base['logits'] and (tv or trace['boundary'] != base['boundary']))
                    or (mask == 'off' and trace['boundary'] != off['boundary'])):
                raise ValueError('Inconsistent CPU distance or boundary')


def verify_pair(runs, meta, cases, prompts, score):
    for reverse, data in zip((False, True), runs, strict=True):
        expected = dict(meta, reverse=reverse)
        if (data['reverse'] is not reverse or data['digest'] != sites.signature([expected, cases])
                or any(data[k] != value for k, value in expected.items())):
            raise ValueError('CPU protocol mismatch')
    rows = runs[0]['rows']
    if sites.signature(rows) != sites.signature(runs[1]['rows']):
        raise ValueError('Order-dependent CPU observations')
    verify_rows(rows, cases, prompts, score, meta['boundary'])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('steps', nargs=2, type=Path)
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    import torch
    if torch.version.cuda is not None:
        raise RuntimeError('Use the CPU-only torch build')
    from scripts import score_spora_history_intervention as score
    from scripts import history_row_loader, deepseek_pooled_address
    from scripts.score_history_sites import contrasts
    probe = score.probe
    tok = score.verified_tokenizer()
    boundary, = tok.encode('</think>', add_special_tokens=False)
    cases = list(probe.crossed_cases())[:16 if args.full else 2]
    prompts = {q: probe.digest(tok.apply_chat_template(
        [dict(role='user', content=q)], add_generation_prompt=True, return_tensors='pt'))
        for q in {c['question'] for c in cases}}
    modules = (cpu, probe, score, probe.runtime, history_row_loader, deepseek_pooled_address,
               probe.loader, sites)
    meta = dict(protocol='cpu-sites-v1', torch=torch.__version__, base=probe.loader.WEIGHT_SHA,
                pins=list(probe.PINS), boundary=boundary,
                source=[sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules])
    raw = [p.read_bytes() for p in args.steps]
    rows = verify_pair(list(map(json.loads, raw)), meta, cases, prompts, score)
    print(json.dumps(dict(scope='development' if args.full else 'smoke',
                          sha256=[sha256(b).hexdigest() for b in raw],
                          comparisons=contrasts(rows, cases, boundary)),
                     allow_nan=False, ensure_ascii=False))


if __name__ == '__main__':
    main()
