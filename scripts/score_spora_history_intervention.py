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


def verify_run(result, tok, *, reverse, crossed=False):
    protocol = dict(base=probe.loader.WEIGHT_SHA, pins=list(probe.PINS), layers=[5, 17],
                    input_rows=True, streamed_mlps=list(probe.STREAM_LAYERS),
                    cap=probe.CAP, limit=96)
    if (result.get('protocol') != ('crossed-v1' if crossed else None)
            or type(reverse) is not bool or result['reverse'] is not reverse
            or any(result[k] != v for k, v in protocol.items())
            or not 0 < result['peak'] <= result['reserved'] <= probe.CAP):
        raise ValueError('Protocol or allocator mismatch')
    rows = result['rows']
    plan = probe.crossed_cases() if crossed else probe.cases()
    for row, case in zip(rows, plan, strict=True):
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


def verify_pair(forward, reverse, tok, *, crossed=False):
    rows = verify_run(forward, tok, reverse=False, crossed=crossed)
    if rows != verify_run(reverse, tok, reverse=True, crossed=crossed):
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


def summarize_crossed(rows, tok):
    """Only consume verified rows, in canonical order."""
    groups, pairs, details = {}, {}, []
    boundary, = tok.encode('</think>', add_special_tokens=False)
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        role = 'switch' if a['mode'] == a['varied'] else 'hold'
        label = a['mode'] + ':' + role
        pair = pairs.setdefault(label, Counter())
        pair['n'] += 1
        both = True
        for row in (a, b):
            ids = row['tokens']
            eos = ids[-1] == tok.eos_token_id
            stage = truncation_stage(tok, ids[:-1] if eos else ids)
            word = probe.VALUE_WORDS[row['expected']]
            correct = eos and row['status'] == word
            both &= correct
            flags = dict(n=1, first=int(ids[0] == boundary), body=int(stage == 'body_started'),
                         eos=int(eos), ambiguous=int(row['status'] == 'ambiguous'), correct=int(correct))
            if not eos:
                flags['truncated:' + stage] = 1
            for key in ('all', label, row['mode'] + ':' + word, row['question'][:2]):
                groups.setdefault(key, Counter()).update(flags)
            details.append(dict(question=row['question'], varied=row['varied'], word=word,
                                status=row['status'], first_tv=row['first_tv'], **flags))
        pair['both_correct'] += int(both and (a['status'] != b['status']) == (role == 'switch'))
    return dict(groups=groups, pairs=pairs, observations=details)


def verified_tokenizer():
    model = probe.loader.MODEL
    for path, pin in ((model / 'model.safetensors', probe.loader.WEIGHT_SHA),
                      *((model / name, pin) for name, pin in TOKENIZER_PINS.items()),
                      (probe.CHECKPOINT, probe.PINS[0]), (probe.SELECTOR, probe.PINS[1])):
        if probe.loader.sha(path) != pin:
            raise ValueError('Source changed: ' + path.name)
    return probe.runtime.AutoTokenizer.from_pretrained(model, local_files_only=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--crossed', action='store_true')
    parser.add_argument('--audit-forward', action='store_true',
                        help='Verify one forward run without scoring')
    parser.add_argument('files', type=Path, nargs='+')
    options = parser.parse_args()
    if len(options.files) != (1 if options.audit_forward else 2):
        parser.error('Supply forward and reverse files, or --audit-forward with one file')
    tok = verified_tokenizer()
    files = [p.read_bytes() for p in options.files]
    runs = [json.loads(data) for data in files]
    if options.audit_forward:
        rows = verify_run(runs[0], tok, reverse=False, crossed=options.crossed)
        print(json.dumps(dict(paired=False, direction='forward', rows=len(rows),
                              sha256=sha256(files[0]).hexdigest())))
        return
    rows = verify_pair(*runs, tok, crossed=options.crossed)
    truncations = Counter(truncation_stage(tok, row['tokens']) for row in rows
                          if row['status'] == 'truncated')
    print(json.dumps(dict(sha256=[sha256(data).hexdigest() for data in files],
                          truncations=truncations,
                          peaks=[(r['peak'], r['reserved']) for r in runs],
                          scores=summarize_crossed(rows, tok) if options.crossed else summarize(rows)),
                     indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
