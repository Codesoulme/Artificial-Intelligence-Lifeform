"""Score paired first steps separately from optional natural completions."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from scripts import history_site_ablation as sites
from scripts import score_spora_history_intervention as score


def contrasts(rows, refs, boundary):
    result = {}
    for mask, traces in rows.items():
        switches, controls = [], []
        for i in range(0, len(refs), 2):
            a, b = refs[i:i + 2]
            pair = traces[i:i + 2]
            item = dict(question=a['question'], tv=pair[1]['first_tv'])
            if a['mode'] != a['varied']:
                controls.append(item)
                continue
            soy, yogurt = [t['boundary'] for _, t in sorted(
                zip((a['expected'], b['expected']), pair), key=lambda x: x[0])]
            switches.append(dict(**item, soy=[soy['probability'], soy['rank']],
                                 yogurt=[yogurt['probability'], yogurt['rank']],
                                 higher=yogurt['probability'] > soy['probability'],
                                 better_rank=yogurt['rank'] < soy['rank'],
                                 soy_first=soy['greedy'] == boundary,
                                 yogurt_first=yogurt['greedy'] == boundary))
        result[mask] = dict(switches=switches, controls=controls)
    result['interaction'] = [
        sum(sign * rows[mask][i]['boundary']['probability']
            for mask, sign in [('both', 1), ('five', -1), ('seventeen', -1), ('off', 1)])
        for i in range(len(refs))]
    return result


def path_changes(rows, refs):
    """Count changed digests, not the magnitude or correctness of the change."""
    result = {}
    for i in range(0, len(refs), 2):
        a, b = refs[i:i+2]
        if (a['arm'] != 'baseline' or b['arm'] != 'swap'
                or any(a[k] != b[k] for k in ('question', 'mode', 'varied'))):
            raise ValueError('Unmatched history pair')
        kind = 'switch' if a['varied'] == a['mode'] else 'control'
        key = f"{a['mode']}:{kind}"
        group = result.setdefault(key, dict(pairs=0, inputs={}, outputs={}))
        group['pairs'] += 1
        # check_trace already establishes identical inputs across all masks per row.
        left, right = rows['both'][i:i+2]
        for layer, x, y in zip(('five', 'seventeen'), left['sites'], right['sites'], strict=True):
            counts = group['inputs'].setdefault(layer, dict(address=0, bank=0, read=0))
            for field in counts:
                counts[field] += int(x[field] != y[field])
        for mask, traces in rows.items():
            x, y = traces[i:i+2]
            counts = group['outputs'].setdefault(mask, dict(five=0, seventeen=0, logits=0, first=0))
            for layer, sx, sy in zip(('five', 'seventeen'), x['sites'], y['sites'], strict=True):
                counts[layer] += int(sx['residual'] != sy['residual'])
            counts['logits'] += int(x['logits'] != y['logits'])
            counts['first'] += int(x['tokens'][0] != y['tokens'][0])
    return result


def answers(data, steps, refs, tok):
    if (data['protocol'] != 'sites-v1' or data['sources'] != list(sites.ARCHIVES)
            or data['limit'] != 96 or type(data['reverse']) is not bool
            or not 0 < data['peak'] <= data['reserved'] <= score.probe.CAP
            or set(data['rows']) != {'five', 'seventeen'}):
        raise ValueError('Unexpected answer protocol')
    results = {}
    for mask, traces in data['rows'].items():
        rows = []
        for trace, step, ref in zip(traces, steps[mask], refs, strict=True):
            tokens = trace['tokens']
            if (not 0 < len(tokens) == trace['steps'] <= 96
                    or any(type(t) is not int or not 0 <= t < 151936 for t in tokens)
                    or tok.eos_token_id in tokens[:-1]
                    or (tokens[-1] != tok.eos_token_id and len(tokens) < 96)
                    or trace['status'] != score.probe.classify(tok, tokens, ref['question'])):
                raise ValueError('Invalid generation boundary or label')
            single = dict(trace, tokens=tokens[:1], steps=1)
            del single['status']
            if single != step:
                raise ValueError('First step mismatch')
            rows.append(dict(trace, **{k: ref[k] for k in ('question', 'varied', 'mode', 'expected')}))
        results[mask] = score.summarize_crossed(rows, tok)
    return results


def compare_answers(singles, refs, off, tok):
    """Compare verified single-reader answers to the original paired development set."""
    both = score.summarize_crossed(refs, tok)
    transitions = {}
    for mask, report in singles.items():
        counts = Counter(gained=0, lost=0, retained=0, neither=0)
        for old, new in zip(both['observations'], report['observations'], strict=True):
            if any(old[k] != new[k] for k in ('question', 'varied', 'word')):
                raise ValueError('Unmatched answer rows')
            if old['correct']:
                counts['retained' if new['correct'] else 'lost'] += 1
            else:
                counts['gained' if new['correct'] else 'neither'] += 1
        transitions[mask] = counts

    # The old off run has a different target assignment. Count stops, not accuracy.
    if set(off) != {r['question'] for r in refs}:
        raise ValueError('Unmatched no-memory questions')
    boundary, = tok.encode('</think>', add_special_tokens=False)
    stops = Counter(n=len(off), eos=0, first=0, body=0, ambiguous=0)
    for question, row in off.items():
        if row['question'] != question or row['arm'] != 'off':
            raise ValueError('Unexpected no-memory row')
        tokens = row['tokens']
        finished = tokens[-1] == tok.eos_token_id
        stage = score.truncation_stage(tok, tokens[:-1] if finished else tokens)
        stops.update(eos=int(finished), first=int(tokens[0] == boundary),
                     body=int(stage == 'body_started'), ambiguous=int(row['status'] == 'ambiguous'))
        if not finished:
            stops['truncated:' + stage] += 1
    return dict(both=both, off=stops, relative_to_both=transitions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('steps', nargs=2, type=Path)
    parser.add_argument('--answers', type=Path)
    args = parser.parse_args()
    tok = score.verified_tokenizer()
    boundary, = tok.encode('</think>', add_special_tokens=False)
    off, refs = sites.references(score, tok)
    rows = sites.paired_steps(args.steps, score, off, refs, boundary)
    report = dict(sha256=[sha256(p.read_bytes()).hexdigest() for p in args.steps],
                  comparisons=contrasts(rows, refs, boundary), path_changes=path_changes(rows, refs))
    if args.answers:
        raw = args.answers.read_bytes()
        report['answer_sha256'] = sha256(raw).hexdigest()
        report['answers'] = answers(json.loads(raw), rows, refs, tok)
        report['comparison'] = compare_answers(report['answers'], refs, off, tok)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
