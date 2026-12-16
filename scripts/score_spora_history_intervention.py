"""Verify matched frozen runs locally without emitting their generated text."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import zip_longest
import json
import math
from pathlib import Path

from scripts import probe_spora_history_intervention as probe
from scripts.history_boundary_audit import TOKENIZER_PINS, truncation_stage


def verify_run(result, tok, *, reverse):
    protocol = dict(base=probe.loader.WEIGHT_SHA, pins=list(probe.PINS), layers=[5, 17],
                    input_rows=True, streamed_mlps=list(probe.STREAM_LAYERS),
                    cap=probe.CAP, limit=96)
    if (type(reverse) is not bool or result['reverse'] is not reverse
            or any(result[k] != v for k, v in protocol.items())
            or not 0 < result['peak'] <= result['reserved'] <= probe.CAP):
        raise ValueError('Protocol or allocator mismatch')
    rows = result['rows']
    for row, case in zip(rows, probe.cases(), strict=True):
        if any(row[k] != v for k, v in json.loads(json.dumps(case)).items()):
            raise ValueError('Unexpected case or order')
        question = case['question']
        ids = tok.apply_chat_template([dict(role='user', content=question)],
                                      add_generation_prompt=True, return_tensors='pt')
        if row['prompt'] != probe.digest(ids):
            raise ValueError('Prompt mismatch')
        tokens = row['tokens']
        if (not 0 < len(tokens) == row['steps'] <= 96
                or any(type(t) is not int or not 0 <= t < 151936 for t in tokens)
                or tok.eos_token_id in tokens[:-1]
                or (len(tokens) < 96 and tokens[-1] != tok.eos_token_id)
                or row['status'] != probe.classify(tok, tokens, question)):
            raise ValueError('Invalid generation boundary or label')
        off = case['arm'] == 'off'
        if (len(row['sites']) != (0 if off else 2)
                or row['prediction'] != (None if off else case['expected'])):
            raise ValueError('Unexpected reader trace')
        if case['arm'] == 'baseline':
            ref = row
        if not 0 <= row['first_tv'] <= 1 or row['same_tokens'] != (tokens == ref['tokens']):
            raise ValueError('Inconsistent paired metrics')
        if row['logits'] == ref['logits'] and row['first_tv'] != 0:
            raise ValueError('Inconsistent first distribution')
        for i, site in enumerate(row['sites']):
            base_site = ref['sites'][i]
            if (site['address'] != base_site['address']
                    or any(not math.isfinite(site[k]) or site[k] < 0
                           for k in ('norm', 'read_l2', 'residual_l2'))):
                raise ValueError('Invalid read address or distance')
            for field in ('read', 'residual'):
                if site[field] == base_site[field] and site[field + '_l2'] != 0:
                    raise ValueError('Inconsistent site distance')
    return rows


def verify_pair(forward, reverse, tok):
    rows = verify_run(forward, tok, reverse=False)
    if rows != verify_run(reverse, tok, reverse=True):
        raise ValueError('Run order affected observations')
    return rows


def first_difference(tokens, baseline):
    """One-based position including EOS; None means equal observed prefixes."""
    return next((i for i, (a, b) in enumerate(zip_longest(tokens, baseline), 1) if a != b), None)


def summarize(rows):
    def correct(row):
        return row['status'] == probe.VALUE_WORDS[row['expected']]

    answer = {}
    for mode in ('past', 'current'):
        group = [r for r in rows if r['mode'] == mode]
        refs = {r['question']: r for r in group if r['arm'] == 'baseline'}
        for arm in probe.ARMS:
            subset = [r for r in group if r['arm'] == arm]
            counts = Counter('correct' if correct(r) else r['status']
                             if r['status'] in ('truncated', 'ambiguous') else 'wrong' for r in subset)
            summary = dict(counts=dict(counts), same_tokens=sum(r['same_tokens'] for r in subset),
                           first_difference=[first_difference(r['tokens'], refs[r['question']]['tokens'])
                                             for r in subset],
                           first_tv=[r['first_tv'] for r in subset])
            if arm in ('history', 'other'):
                summary['both_correct'] = sum(correct(r) and correct(refs[r['question']]) for r in subset)
                for field in ('read_l2', 'residual_l2'):
                    values = [site[field] for r in subset for site in r['sites']]
                    summary[field] = [min(values), max(values)]
            answer[mode + ':' + arm] = summary
    return answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit-forward', action='store_true',
                        help='Verify one forward run without scoring')
    parser.add_argument('files', type=Path, nargs='+')
    options = parser.parse_args()
    if len(options.files) != (1 if options.audit_forward else 2):
        parser.error('Supply forward and reverse files, or --audit-forward with one file')
    model = probe.loader.MODEL
    for path, pin in ((model / 'model.safetensors', probe.loader.WEIGHT_SHA),
                      *((model / name, pin) for name, pin in TOKENIZER_PINS.items()),
                      (probe.CHECKPOINT, probe.PINS[0]), (probe.SELECTOR, probe.PINS[1])):
        if probe.loader.sha(path) != pin:
            raise ValueError('Source changed: ' + path.name)
    tok = probe.runtime.AutoTokenizer.from_pretrained(model, local_files_only=True)
    files = [p.read_bytes() for p in options.files]
    runs = [json.loads(data) for data in files]
    if options.audit_forward:
        rows = verify_run(runs[0], tok, reverse=False)
        print(json.dumps(dict(paired=False, direction='forward', rows=len(rows),
                              sha256=sha256(files[0]).hexdigest())))
        return
    rows = verify_pair(*runs, tok)
    truncations = Counter(truncation_stage(tok, row['tokens']) for row in rows
                          if row['status'] == 'truncated')
    print(json.dumps(dict(sha256=[sha256(data).hexdigest() for data in files],
                          truncations=truncations,
                          peaks=[(r['peak'], r['reserved']) for r in runs],
                          scores=summarize(rows)), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
