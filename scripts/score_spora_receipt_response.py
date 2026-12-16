"""Compare visible output segments under receipt-owner swaps in one sealed trial."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scripts import score_spora_receipt_binding as binding
from scripts.score_spora_receipt_sources import pinned
from scripts import score_spora_reschedule_cross as reschedule
from spora.generation_trace import split_output


REVIEW = 'f77fb1ea7d0a25d7e837dbd0f87bf6a1194393b7195ec0c562eb63071e383b75'


def segments(tok, tokens):
    output = split_output(tok, tokens, True)
    if (output['status'] != 'observed' or not output['ended'] or not output['answer']
            or tokens.index(tok.eos_token_id) != len(tokens)-1):
        raise ValueError('Expected one complete native output')
    end = output['boundary']
    return tokens[:end], tokens[end+1:-1], ' '.join(output['reasoning'].split())


def compare(tok, sequences, labels):
    expected = binding.baseline('ledger')
    result = {}
    for task in binding.TASKS:
        counts = Counter(pairs=0, reasoning_changed=0, normalized_changed=0, body_changed=0,
                         value_changed=0, reasoning_only=0, reasoning_changed_same_value=0,
                         unchanged_output=0, grade_changed=0, both_correct=0, both_strict=0,
                         reversed=0, denied_acceptance=0)
        for i in range(len(binding.TABLE)):
            # Orient every pair from pending to confirmed without changing the question.
            applied = i % 2
            keys = [f'{task}{1-applied}', f'{task}{applied}']
            left, right = [segments(tok, sequences[k][i]) for k in keys]
            values = [labels[k][i][:-1] for k in keys]
            truth = [expected[k][i][:-1] for k in keys]
            strict = [code == expected[k][i] for code, k in zip((labels[k][i] for k in keys), keys, strict=True)]
            if not all(values):
                raise ValueError('Missing reviewed value')
            reasoning, body, normalized = [a != b for a, b in zip(left, right, strict=True)]
            changed = values[0] != values[1]
            if changed and not body:
                raise ValueError('Different reviewed values for identical answer tokens')
            counts.update(pairs=1, reasoning_changed=reasoning, normalized_changed=normalized,
                          body_changed=body, value_changed=changed, reasoning_only=reasoning and not body,
                          reasoning_changed_same_value=reasoning and not changed,
                          unchanged_output=not reasoning and not body,
                          grade_changed=labels[keys[0]][i] != labels[keys[1]][i], both_correct=values == truth,
                          both_strict=all(strict),
                          reversed=values == truth[::-1], denied_acceptance='R' in values)
        result[task] = dict(counts)
    return result


def score(root, tok):
    review = pinned(root/'review.json', REVIEW)
    reference = binding.summarize(root, review)['model']
    files = pinned(root/'result.json', review['result'])['files']
    sequences = {k: pinned(root/(k+'.json'), files[k])['sequences'] for k in binding.KEYS}
    results = compare(tok, sequences, review['labels'])
    for task in binding.TASKS:
        if results[task]['both_correct'] != reference[task+'_values']['owner_pairs']:
            raise ValueError('Owner pair scoring mismatch')
    return results


def compare_reschedule(root, tok, review_path):
    review = pinned(review_path, 'f6c61ee1d9546e4cee834cb239ccbe69b9bdabc2125170fceda170dbb1db8fcf')
    plan = pinned(root/'plan.json', review['plan'])
    result = pinned(root/'result.json', review['result'])
    sequences = {k: pinned(root/(k+'.json'), result['files'][k])['sequences'] for k in reschedule.MASKS}
    targets = reschedule.check_inputs(plan['rows'])
    output = {}
    for name in ('relevant', 'unrelated'):
        counts = Counter(pairs=0, reasoning_changed=0, normalized_changed=0, body_changed=0,
                         value_changed=0, reasoning_only=0, reasoning_changed_same_value=0,
                         unchanged_output=0, both_correct=0, both_strict=0)
        for i in range(8):
            mine, theirs = ('01', '10') if i % 2 else ('10', '01')
            if name == 'relevant':
                edges = ((('00', i), (mine, i)), ((theirs, i), ('11', i)))
            else:
                edges = ((('00', i), (theirs, i)), ((mine, i), ('11', i)))
            for left_key, right_key in edges:
                left = segments(tok, sequences[left_key[0]][left_key[1]])
                right = segments(tok, sequences[right_key[0]][right_key[1]])
                codes = [review['labels'][key][index] for key, index in (left_key, right_key)]
                values = [code[:-1] for code in codes]
                truths = [targets[key, index] for key, index in (left_key, right_key)]
                if values[0] != values[1] and not (left[1] != right[1]):
                    raise ValueError('Different reviewed times for identical answer tokens')
                reasoning, body = left[0] != right[0], left[1] != right[1]
                normalized = left[2] != right[2]
                correct = [value == truth for value, truth in zip(values, truths, strict=True)]
                counts.update(pairs=1, reasoning_changed=reasoning, normalized_changed=normalized,
                              body_changed=body, value_changed=values[0] != values[1],
                              reasoning_only=reasoning and not body,
                              reasoning_changed_same_value=reasoning and values[0] == values[1],
                              unchanged_output=not reasoning and not body,
                              both_correct=all(correct),
                              both_strict=all(ok and code.endswith('+') for ok, code in zip(correct, codes, strict=True)))
        output[name] = dict(counts)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--reschedule-review', type=Path)
    args = parser.parse_args()
    from scripts.deepseek_local_baseline import AutoTokenizer, MODEL

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    result = dict(receipt_binding=score(args.root, tokenizer))
    if args.reschedule_review:
        result['reschedule'] = compare_reschedule(args.root.parent/'spora-reschedule-cross-v1-20261216',
                                                  tokenizer, args.reschedule_review)
    print(json.dumps(result, indent=2))
