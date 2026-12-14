"""Secondary analysis of explicit answer markers; never changes the original gate."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_time_examples as experiment

audit, probe = experiment.audit, experiment.probe


def explicit_value(text):
    marker = re.search(r'答案(?:是)?[：:]([^：:]+)$', text)
    boxes = re.findall(r'\\boxed\{([0-9])\}', text)
    values = re.findall('[0-9]', marker[1]) if marker else boxes
    if (len(values) != 1 or any(v != values[0] for v in boxes)
            or re.search(r'[不没未非否无?？]|可能|也许', text)):
        return None
    return values[0]


def continued_answers(tok, previous, rows):
    counts = Counter()
    for i, row in enumerate(previous):
        tail = rows[i]['tail']
        tokens = row['output']['tokens']
        if not tail:
            if tokens[-1] != tok.eos_token_id:
                raise ValueError('Missing extension')
            continue
        if tokens[-1] == tok.eos_token_id:
            raise ValueError('Unexpected extension')
        if tail[-1] != tok.eos_token_id:
            counts['unfinished'] += 1
            continue
        text = tok.decode(tokens+tail[:-1], skip_special_tokens=False)
        if '</think>' in text or '<think>' in text:
            counts['extra_boundary'] += 1
            continue
        value = explicit_value(text)
        expected = row['spec']['values'][0]
        counts['unscored' if value is None else 'target' if value == expected else 'other'] += 1
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('results', type=Path)
    parser.add_argument('sha256')
    args = parser.parse_args()
    obj = audit.pinned_json(args.results, args.sha256)
    paths = (Path(experiment.__file__), Path(probe.__file__), Path(audit.__file__))
    if (obj['sources'] != {p.name:audit.sha(p) for p in paths} or obj['previous'] != experiment.SECOND_PIN
            or obj['model'] != audit.WEIGHT_SHA or obj['publishable'] is not False
            or obj['posthoc'] is not True or obj['synthetic'] is not True):
        raise ValueError('Changed bindings')
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    first = audit.pinned_json(probe.PREVIOUS, probe.PIN)
    second = audit.pinned_json(experiment.SECOND, experiment.SECOND_PIN)
    counts = continued_answers(tok, first['rows'], second['rows'])
    summary = []
    for row, (idx, start, _, expected) in zip(obj['rows'], experiment.cases(tok), strict=True):
        mismatch = audit.first_difference(row['tokens'], expected)
        if row['index'] != idx or row['mismatch'] != mismatch or ('native' in row) != (idx in experiment.PAIRS[0]):
            raise ValueError('Changed pairing or token comparison')
        item = dict(index=idx, exact=mismatch is None)
        if 'native' in row:
            raw = row['native']
            ids = raw['tokens']
            options = start['context']['options']
            eos = options['eos_token_id']
            if (not ids or len(ids) > options['max_new_tokens'] or eos in ids[:-1]
                    or (ids[-1] != eos and len(ids) != options['max_new_tokens'])):
                raise ValueError('Changed stop position')
            decoded = experiment.split_output(tok, ids, True)
            if (raw['capture'] != 'returned_sequences' or
                    any(raw[k] != decoded[k] for k in ('ended','answer','boundary','status'))):
                raise ValueError('Native record differs from decoded tokens')
            item.update(native_ended=decoded['ended'], native_status=decoded['status'],
                        answer_marker_matches=explicit_value(decoded['answer']) == first['rows'][idx]['spec']['values'][0])
        summary.append(item)
    print(json.dumps(dict(posthoc_extended=counts, examples=summary)))


if __name__ == '__main__':
    main()
