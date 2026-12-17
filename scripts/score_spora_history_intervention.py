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


def verify_boundary(row, boundary):
    stats = row.get('boundary')
    if not isinstance(stats, dict):
        raise ValueError('Missing boundary observation')
    p, rank, first, ties = (stats.get(k) for k in ('probability', 'rank', 'greedy', 'tied_top'))
    # The rank counts strictly larger probabilities; argmax breaks ties by index.
    if (type(p) is not float or not 0 <= p <= 1
            or type(rank) is not int or not 1 <= rank <= 151936
            or type(first) is not int or first != row['tokens'][0]
            or type(ties) is not int or not 1 <= ties <= 151936
            or p * max(rank, ties) > 1 + 1e-12
            or (rank == 1 and (p < 1 / 151936 or first > boundary
                               or (ties == 1 and first != boundary)))
            or (rank > 1 and (first == boundary or ties >= rank))):
        raise ValueError('Inconsistent boundary observation')


def verify_run(result, tok, *, reverse, crossed=False, holdout=False):
    protocol = dict(base=probe.loader.WEIGHT_SHA, pins=list(probe.PINS), layers=[5, 17],
                    input_rows=True, streamed_mlps=list(probe.STREAM_LAYERS),
                    cap=probe.CAP, limit=96)
    name = 'crossed-holdout-v1' if holdout else 'crossed-v1' if crossed else None
    if ((crossed and holdout) or result.get('protocol') != name
            or type(reverse) is not bool or result['reverse'] is not reverse
            or any(result[k] != v for k, v in protocol.items())
            or not 0 < result['peak'] <= result['reserved'] <= probe.CAP):
        raise ValueError('Protocol or allocator mismatch')
    rows = result['rows']
    plan = probe.crossed_cases(holdout=holdout) if crossed or holdout else probe.cases()
    if holdout:
        boundary, = tok.encode('</think>', add_special_tokens=False)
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
        if holdout:
            verify_boundary(row, boundary)
            change = abs(row['boundary']['probability'] - ref['boundary']['probability'])
            if (change > row['first_tv'] + 1e-12
                    or (row['logits'] == ref['logits'] and row['boundary'] != ref['boundary'])):
                raise ValueError('Inconsistent paired boundary')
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


def verify_pair(forward, reverse, tok, *, crossed=False, holdout=False):
    rows = verify_run(forward, tok, reverse=False, crossed=crossed, holdout=holdout)
    if rows != verify_run(reverse, tok, reverse=True, crossed=crossed, holdout=holdout):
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


def summarize_crossed(rows, tok, *, holdout=False):
    """Only consume verified rows, in canonical order."""
    groups, pairs, details = {}, {}, []
    contrasts = []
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
        if holdout and role == 'switch':
            soy, yogurt = sorted((a, b), key=lambda r: r['expected'])
            contrasts.append(dict(
                question=a['question'], both_correct=both,
                higher=yogurt['boundary']['probability'] > soy['boundary']['probability'],
                better_rank=yogurt['boundary']['rank'] < soy['boundary']['rank'],
                targets={probe.VALUE_WORDS[r['expected']]: dict(
                    probability=r['boundary']['probability'], rank=r['boundary']['rank'],
                    first=r['tokens'][0] == boundary) for r in (soy, yogurt)}))
    result = dict(groups=groups, pairs=pairs, observations=details)
    if holdout:
        result['contrasts'] = contrasts
    return result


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
    protocol = parser.add_mutually_exclusive_group()
    protocol.add_argument('--crossed', action='store_true')
    protocol.add_argument('--holdout', action='store_true')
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
        rows = verify_run(runs[0], tok, reverse=False, crossed=options.crossed, holdout=options.holdout)
        print(json.dumps(dict(paired=False, direction='forward', rows=len(rows),
                              sha256=sha256(files[0]).hexdigest())))
        return
    rows = verify_pair(*runs, tok, crossed=options.crossed, holdout=options.holdout)
    scores = (summarize_crossed(rows, tok, holdout=options.holdout)
              if options.crossed or options.holdout else summarize(rows))
    truncations = Counter(truncation_stage(tok, row['tokens']) for row in rows
                          if row['status'] == 'truncated')
    print(json.dumps(dict(sha256=[sha256(data).hexdigest() for data in files],
                          truncations=truncations,
                          peaks=[(r['peak'], r['reserved']) for r in runs],
                          scores=scores),
                     indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
