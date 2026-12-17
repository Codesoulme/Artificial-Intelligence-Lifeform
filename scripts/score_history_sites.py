"""Score paired first steps separately from optional natural completions."""
import argparse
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
                  comparisons=contrasts(rows, refs, boundary))
    if args.answers:
        raw = args.answers.read_bytes()
        report['answer_sha256'] = sha256(raw).hexdigest()
        report['answers'] = answers(json.loads(raw), rows, refs, tok)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
