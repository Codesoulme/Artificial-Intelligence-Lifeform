"""Independently check terminal actions and compare paired, unformatted answers."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from scripts.score_spora_receipt_sources import pinned
from spora.generation_trace import split_output


PLAN = 'b36013ac070812faf2addeeb1891a3c2ba150bd9a34f8a28a58cc3b76cfec8a1'
TABLE = (('陶笛课', '08:35', '09:20'), ('蜡染课', '15:05', '14:10'),
         ('手鼓课', '12:15', '11:10'), ('版画课', '16:25', '17:35'))
CLOCK = re.compile(r'(?<!\d)(?<!\d[:：])([01]?\d|2[0-3])[:：]([0-5]\d)(?!\d|[:：]\d)')
BOX = re.compile(r'\\boxed\{([^{}]*)\}')


def check(rows, ledgers):
    expected = []
    for case in range(2):
        base = ledgers[f'{case}.json']
        if [e['kind'] for e in base] != ['ui.generated', 'ui.rendered', 'ui.action', 'ui.delivery']*2:
            raise ValueError('Changed request history')
        history = ''
        for j in range(2):
            name, old, new = TABLE[case*2+j]
            history += f'{name}原定{old}开始。{name}改到{new}的申请已受理。'
            gen, render, action, accepted = base[4*j:4*j+4]
            if (gen['payload']['spec']['root']['props']['label'] != name+'改到'+new
                    or any(e['payload']['generated_event_id'] != gen['event_id'] for e in (render, action))
                    or accepted['payload'] != dict(action_event_id=action['event_id'], notice='accepted')):
                raise ValueError('Mismatched acceptance')
        for target in range(2):
            for n in range(4):
                bits = f'{n:02b}'
                mask = bits[::-1] if target else bits
                source = f'{case}-{mask}.json'
                events = ledgers[source]
                if len(events) != 10 or events[:8] != base:
                    raise ValueError('Unexpected branch')
                text = history
                for offset, j in enumerate((case, 1-case)):
                    name, old, new = TABLE[case*2+j]
                    applied = mask[j] == '1'
                    clock = new if applied else old
                    minute = 60*int(clock[:2])+int(clock[3:])
                    outcome, gen, action = events[8+offset], base[4*j], base[4*j+2]
                    if (outcome['kind'] != 'ui.outcome' or outcome['payload'] != dict(
                            action_event_id=action['event_id'], generated_event_id=gen['event_id'],
                            ui_instance_id=gen['payload']['ui_instance_id'], applied=applied,
                            state_code=f'minute-{minute}')):
                        raise ValueError('Mismatched terminal evidence')
                    text += name+'改期结果：'+('成功。' if applied else '拒绝。')
                    if j == target:
                        row = dict(source=source, case=case, target=target, bits=bits, expected=minute,
                                   action=action['event_id'], outcome=outcome['event_id'])
                row['question'] = text+'\n根据记录，'+TABLE[case*2+target][0]+'现在几点开始？'
                expected.append(row)
    if rows != expected:
        raise ValueError('Changed question or target')


def extract(tok, sequence, *, boxed=False):
    parsed = split_output(tok, sequence, True)
    if not parsed['ended'] or parsed['status'] != 'observed' or not parsed['answer']:
        return 'incomplete', None, None, None
    text = parsed['answer']
    if boxed:
        # Secondary analysis only. Never select the last of several competing boxes.
        boxes = BOX.findall(text)
        text = boxes[0].strip() if len(boxes) == 1 and CLOCK.fullmatch(boxes[0].strip()) else ''
    times = {60*int(h)+int(m) for h, m in CLOCK.findall(text)}
    category = 'unique' if len(times) == 1 else 'multiple' if times else 'missing'
    value = next(iter(times)) if category == 'unique' else None
    return category, value, ' '.join(parsed['reasoning'].split()), sequence[parsed['boundary']+1:]


def grade(tok, rows, sequences, *, boxed=False):
    if len(rows) != 16 or len(sequences) != 16:
        raise ValueError('Incomplete grid')
    data = [extract(tok, seq, boxed=boxed) for seq in sequences]
    hits = [item[1] == row['expected'] for item, row in zip(data, rows, strict=True)]
    counts = Counter(category for category, *_ in data)
    counts.update(correct=sum(hits), grids=sum(all(hits[i:i+4]) for i in range(0, 16, 4)))
    for i, (_, value, _, _) in enumerate(data):
        applied = bool(i & 2)
        counts['success_correct' if applied else 'rejection_correct'] += hits[i]
        counts['stale' if applied else 'false_update'] += value == rows[i ^ 2]['expected']
    output = dict(answers=dict(counts))
    for name, flag in [('target', 2), ('other', 1)]:
        pairs = Counter(pairs=0, complete=0, reasoning_changed=0, body_changed=0,
                        comparable=0, time_changed=0, both_correct=0)
        for i in range(16):
            if i & flag:
                continue
            j = i ^ flag
            a, b = data[i], data[j]
            full = a[2] is not None and b[2] is not None
            timed = a[1] is not None and b[1] is not None
            pairs.update(pairs=1, complete=full, reasoning_changed=full and a[2] != b[2],
                         body_changed=full and a[3] != b[3], comparable=timed,
                         time_changed=timed and a[1] != b[1], both_correct=hits[i] and hits[j])
        output[name] = dict(pairs)
    return output


def score(root, result_pin, tok):
    plan = pinned(root/'plan.json', PLAN)
    result = pinned(root/'result.json', result_pin)
    if result['protocol']['plan'] != PLAN or not plan['synthetic'] or plan['updates'] != 0:
        raise ValueError('Different experiment')
    ledgers = {k: pinned(root/'source'/k, v)['state']['ledger_events'] for k, v in plan['sources'].items()}
    check(plan['rows'], ledgers)
    sequences = []
    for name in ('a', 'b'):
        batch = pinned(root/(name+'.json'), result['files'][name])['sequences']
        if len(batch) != 8 or [len(s) for s in batch] != [r['length'] for r in result['summary'][name]]:
            raise ValueError('Wrong batch')
        sequences.extend(batch)
    return dict(registered=grade(tok, plan['rows'], sequences),
                post_hoc_boxed=grade(tok, plan['rows'], sequences, boxed=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('result')
    args = parser.parse_args()
    from scripts.deepseek_local_baseline import AutoTokenizer, MODEL

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    print(json.dumps(score(args.root, args.result, tokenizer), indent=2))
