"""Single-run diagnostics only. No model imports or generated text in the report."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from spora.value_vocabulary import VALUE_WORDS


MODEL = Path(__file__).resolve().parents[1] / 'runs/open-base-deepseek-r1-1.5b-ad9f0ae'
TOKENIZER_PINS = {
    'tokenizer.json': '88145e3c3249adc2546ede277e9819d6e405e19072456e4b521cbc724bd60773',
    'tokenizer_config.json': '8ac8c85fb242563c2260baec0909debd69d718af6a0b3d90e6cab62b4d341cd5',
}


def classify_text(text, question):
    if text.count('</think>') != 1:
        return 'ambiguous'
    answer = text.split('</think>')[1].strip().rstrip('。.!！')
    subject = question.split('喜欢喝')[0]
    for word in VALUE_WORDS:
        if answer in (word, f'{subject}喜欢喝{word}', f'{subject[:2]}喜欢喝{word}'):
            return word
    return 'ambiguous'


def truncation_stage(tok, tokens):
    text = tok.decode(tokens, skip_special_tokens=False)
    if '</think>' not in text:
        return 'no_boundary'
    if text.count('</think>') != 1:
        return 'multiple_boundaries'
    return 'body_started' if text.partition('</think>')[2].strip() else 'no_body'


def audit(run, tok, eos):
    rows = run['rows']
    if run['limit'] != 96 or len(rows) != 16 or type(run['reverse']) is not bool:
        raise ValueError('Unexpected run shape')
    boundary = tok.token_to_id('</think>')
    if boundary is None or eos is None or boundary == eos:
        raise ValueError('Missing or invalid delimiters')
    groups = {}
    questions = {}
    sequences = set()
    arms = ('baseline', 'history', 'other', 'off')
    for row in rows:
        mode, arm, value = row['mode'], row['arm'], row['expected']
        question = row['question']
        conditions = questions.setdefault(question, {})
        if (arm in conditions or mode not in ('past', 'current') or arm not in arms
                or type(value) is not int or not 0 <= value < len(VALUE_WORDS)):
            raise ValueError('Unexpected condition')
        conditions[arm] = mode
        ids = row['tokens']
        if (not 0 < len(ids) == row['steps'] <= 96
                or any(type(i) is not int or not 0 <= i < 151936 for i in ids)
                or eos in ids[:-1] or (ids[-1] != eos and len(ids) != 96)):
            raise ValueError('Inconsistent stop')
        status = ('truncated' if ids[-1] != eos else
                  classify_text(tok.decode(ids[:-1], skip_special_tokens=False), question))
        if row['status'] != status:
            raise ValueError('Inconsistent label')
        word = VALUE_WORDS[value]
        group = mode + ':' + ('off' if arm == 'off' else 'on') + ':' + word
        counts = groups.setdefault(group, Counter())
        counts['n'] += 1
        counts['boundary_first'] += int(ids[0] == boundary)
        if ids[-1] != eos:
            counts['truncated:' + truncation_stage(tok, ids)] += 1
        elif status == word:
            counts['reported_correct'] += 1
            sequences.add(tuple(ids))
        else:
            counts['other_finished'] += 1
    if (any(len(c) != len(arms) or len(set(c.values())) != 1 for c in questions.values())
            or Counter(c['baseline'] for c in questions.values()) != {'past': 2, 'current': 2}):
        raise ValueError('Incomplete matched questions')
    lengths = {w: len(tok.encode(w, add_special_tokens=False).ids)
               for w in sorted({VALUE_WORDS[r['expected']] for r in rows})}
    return dict(direction='reverse' if run['reverse'] else 'forward', paired=False,
                target_lengths=lengths, distinct_reported_correct=len(sequences), groups=groups)


def pinned_tokenizer():
    from tokenizers import Tokenizer

    files = {name: (MODEL / name).read_bytes() for name in TOKENIZER_PINS}
    if any(sha256(files[name]).hexdigest() != pin for name, pin in TOKENIZER_PINS.items()):
        raise ValueError('Tokenizer mismatch')
    tok = Tokenizer.from_buffer(files['tokenizer.json'])
    eos = tok.token_to_id(json.loads(files['tokenizer_config.json'])['eos_token']['content'])
    if eos is None:
        raise ValueError('Missing EOS')
    return tok, eos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('file', type=Path)
    args = parser.parse_args()
    tok, eos = pinned_tokenizer()
    data = args.file.read_bytes()
    result = audit(json.loads(data), tok, eos)
    print(json.dumps(dict(sha256=sha256(data).hexdigest(), **result), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
