"""Compare visible output segments and reviewed conclusions in two sealed trials."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scripts import score_spora_receipt_binding as binding
from scripts import score_spora_reschedule_cross as reschedule
from scripts.score_spora_receipt_sources import pinned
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
            strict = all(labels[k][i] == expected[k][i] for k in keys)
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
                          both_strict=strict,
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
        if (results[task]['both_correct'] != reference[task+'_values']['owner_pairs']
                or results[task]['both_strict'] != reference[task]['owner_pairs']):
            raise ValueError('Owner pair scoring mismatch')
    return results


def compare_times(tok, sequences, labels, targets):
    parts = {(mask, i): segments(tok, seq) for mask in reschedule.MASKS
             for i, seq in enumerate(sequences[mask])}
    output = {}
    for name in ('relevant', 'unrelated'):
        counts = Counter(pairs=0, reasoning_changed=0, normalized_changed=0, body_changed=0,
                         value_changed=0, reasoning_only=0, reasoning_changed_same_value=0,
                         unchanged_output=0, both_correct=0, both_strict=0, comparable=0,
                         ambiguous_pairs=0, value_unchanged=0, changed_to_correct=0,
                         changed_to_wrong=0, changed_both_wrong=0, unchanged_both_wrong=0)
        for i in range(8):
            mine, theirs = ('01', '10') if i % 2 else ('10', '01')
            if name == 'relevant':
                edges = ((('00', i), (mine, i)), ((theirs, i), ('11', i)))
            else:
                edges = ((('00', i), (theirs, i)), ((mine, i), ('11', i)))
            for left_key, right_key in edges:
                left, right = parts[left_key], parts[right_key]
                codes = [labels[key][index] for key, index in (left_key, right_key)]
                truths = [targets[left_key], targets[right_key]]
                if (truths[0] != truths[1]) != (name == 'relevant'):
                    raise ValueError('Wrong receipt intervention')
                reasoning, body = left[0] != right[0], left[1] != right[1]
                counts.update(pairs=1, reasoning_changed=reasoning, normalized_changed=left[2] != right[2],
                              body_changed=body, reasoning_only=reasoning and not body,
                              unchanged_output=not reasoning and not body)
                # A complete answer may still lack a unique reviewed time.
                if '?' in codes:
                    counts['ambiguous_pairs'] += 1
                    continue
                before, after = [code[:-1] for code in codes]
                changed = before != after
                if changed and not body:
                    raise ValueError('Different reviewed times for identical answer tokens')
                old_ok, new_ok = before == truths[0], after == truths[1]
                counts.update(comparable=1, value_changed=changed, value_unchanged=not changed,
                              reasoning_changed_same_value=reasoning and not changed,
                              both_correct=old_ok and new_ok,
                              both_strict=codes == [truth+'+' for truth in truths],
                              changed_to_correct=changed and not old_ok and new_ok,
                              changed_to_wrong=changed and old_ok and not new_ok,
                              changed_both_wrong=changed and not old_ok and not new_ok,
                              unchanged_both_wrong=not changed and not old_ok and not new_ok)
        output[name] = dict(counts)
    return output


def compare_reschedule(root, tok, review_path):
    review = pinned(review_path, 'f6c61ee1d9546e4cee834cb239ccbe69b9bdabc2125170fceda170dbb1db8fcf')
    reference = reschedule.summarize(root, review)
    plan = pinned(root/'plan.json', review['plan'])
    result = pinned(root/'result.json', review['result'])
    sequences = {k: pinned(root/(k+'.json'), result['files'][k])['sequences'] for k in reschedule.MASKS}
    output = compare_times(tok, sequences, review['labels'], reschedule.check_inputs(plan['rows']))
    for name, group in [('relevant', 'own'), ('unrelated', 'unrelated')]:
        counts = output[name]
        if reference[group] != dict(total=counts['pairs'], two_times=counts['comparable'],
                                    unchanged=counts['value_unchanged'], correct=counts['both_correct'],
                                    strict=counts['both_strict']):
            raise ValueError('Time pair scoring mismatch')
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
