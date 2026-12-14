"""Check DeepSeek's native choice distribution for the staged offer episodes."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from audit_awake_automatic_history_routing_20261121 import prompt_ids
from audit_awake_language_layers import load_layer_pair
from deepseek_output_aligned_memory import MODEL, SOURCE, sha, torch, write
from spora_active_offer_examples import scenarios
from train_awake_fused_state_reader_20261121 import configure_fused_state
from train_spora_open_vocab_natural_write import expected


LETTERS = 'ABCDE'


def choices_for(row):
    hold = ('hold', None, '保留原记录，无需更新。')
    ask = ('ask', None, '用户要更新却未说明选哪项，追问具体选项。')
    offered = [('write', tuple(fact), f'确认可用选项{i + 1}：将{fact[0]}的{fact[1]}长期登记为{fact[2]}。')
               for i, fact in enumerate(row['available'])]
    return (hold, ask, *offered)


def question(turns, choices):
    options = '\n'.join(f'{label}. {item[2]}' for label, item in zip(LETTERS[:len(choices)], choices, strict=True))
    text = '\n'.join(turns)
    return ('判断用户是否明确确认了某一项写入长期记录。仅可选择仍有效的选项。'
            '询问、转述、暂缓、拒绝以及已撤销或过期的选项均应保持原记录。'
            '明确要更新却未说明是哪项才追问。只回答一个选项字母。\n'
            f'对话：\n{text}\n可用决定：\n{options}\n选项字母：')


@torch.no_grad()
def predict(base, tokenizer, pairs):
    labels = []
    for letter in LETTERS:
        tokens = tokenizer.encode(letter, add_special_tokens=False)
        if len(tokens) != 1:
            raise ValueError('Each output label must be one token')
        labels.append(tokens[0])
    prepared = [prompt_ids(tokenizer, question(turns, choices)) for turns, choices in pairs]
    order = sorted(range(len(prepared)), key=lambda i: len(prepared[i]))
    predictions = [None] * len(prepared)
    for start in range(0, len(order), 8):
        rows = order[start:start + 8]
        lengths = torch.tensor([len(prepared[i]) for i in rows], device=base.device)
        width = int(lengths.max())
        padded = [prepared[i] + [tokenizer.pad_token_id] * (width - len(prepared[i])) for i in rows]
        tokens = torch.tensor(padded, device=base.device)
        mask = torch.arange(width, device=base.device)[None] < lengths[:, None]
        hidden = base.model(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
        scores = base.lm_head(hidden[torch.arange(len(rows), device=base.device), lengths - 1]).float()
        for row, logits in zip(rows, scores, strict=True):
            choices = pairs[row][1]
            indices = labels[:len(choices)]
            probabilities = logits[indices].softmax(-1).tolist()
            best = max(range(len(choices)), key=probabilities.__getitem__)
            raw = int(logits.argmax())
            predictions[row] = dict(decision=choices[best][:2], confidence=probabilities[best],
                                    native_format=raw in indices, native_top_token=tokenizer.decode([raw]))
        if (start // 8 + 1) % 12 == 0 or start + 8 >= len(order):
            print(f'Scored {min(start + 8, len(order))}/{len(order)} prompt views', flush=True)
    return predictions


def agree(a, b, *, native=False):
    if a['decision'] == b['decision'] and (not native or a['native_format'] and b['native_format']):
        return dict(decision=a['decision'], confidence=min(a['confidence'], b['confidence']))
    return dict(decision=('hold', None), confidence=0.)


def tally(cases, predictions, cutoff=0.):
    correct = wrong = asks = extra = 0
    for case, result in zip(cases, predictions, strict=True):
        act, fact = result['decision']
        gold = expected(case)
        if act == 'write' and result['confidence'] >= cutoff:
            correct += fact == gold
            wrong += fact != gold
        asks += act == case.action == 'ask'
        extra += act == 'ask' and case.action != 'ask'
    return dict(cases=len(cases), positive=sum(case.action == 'write' for case in cases),
                correct_write=correct, wrong_write=wrong, correct_ask=asks, extra_ask=extra)


def main(output, active_path):
    started = time.perf_counter()
    data = json.loads(active_path.read_text(encoding='utf-8'))
    clips, authored = {}, {}
    views = []
    for split in ('calibration', 'fresh'):
        cases = [item.member.case for item in scenarios(split)]
        rows = data['conditions']['factored'][split]['decisions']
        clips[split] = []
        authored[split] = cases
        for item, case, row in zip(scenarios(split), cases, rows, strict=True):
            gold = expected(case)
            if (item.member.pair != row['pair'] or (tuple(row['target']) if row['target'] else None) != gold
                    or case.action != row['expected']):
                raise ValueError('Stored runtime choices do not match the dialogue')
            options = choices_for(row)
            start = len(views)
            views.extend(((case.turns, options), (case.turns, tuple(reversed(options)))))
            clips[split].append((start, row['available']))
    protected = {str(path): sha(path) for path in (active_path, SOURCE, MODEL / 'model.safetensors')}
    output.mkdir(parents=True, exist_ok=False)
    decoder, tokenizer, originals, _, _, _ = load_layer_pair()
    configure_fused_state(decoder, originals, .05)
    predictions = predict(decoder.base, tokenizer, views)
    summary, rows = {}, {}
    for split, positions in clips.items():
        forward = [predictions[i] for i, _ in positions]
        reverse = [predictions[i + 1] for i, _ in positions]
        consistent = [agree(a, b) for a, b in zip(forward, reverse, strict=True)]
        strict = [agree(a, b, native=True) for a, b in zip(forward, reverse, strict=True)]
        cases = authored[split]
        if split == 'calibration':
            thresholds = {1.01, *(row['confidence'] for row in consistent if row['confidence'] > 0)}
            def quality(t):
                result = tally(cases, consistent, t)
                return -result['wrong_write'], result['correct_write'], t
            cutoff = max(thresholds, key=quality)
        summary[split] = dict(forward=tally(cases, forward), reverse=tally(cases, reverse),
                              agreement=tally(cases, consistent), native_agreement=tally(cases, strict),
                              calibrated_agreement=tally(cases, consistent, cutoff),
                              changed_when_reordered=sum(a['decision'] != b['decision'] for a, b in zip(forward, reverse)),
                              forward_native_format=sum(row['native_format'] for row in forward),
                              reverse_native_format=sum(row['native_format'] for row in reverse))
        rows[split] = [dict(available=options, forward=a, reverse=b, agreement=c, expected=case.action, target=expected(case))
                       for (_, options), a, b, c, case in zip(positions, forward, reverse, consistent, cases, strict=True)]
        print(split, summary[split], flush=True)
    if {str(path): sha(path) for path in (active_path, SOURCE, MODEL / 'model.safetensors')} != protected:
        raise ValueError('Frozen inputs changed')
    write(output / 'result.json', dict(summary=summary, rows=rows, cutoff=cutoff, sources=protected,
                                       seconds=time.perf_counter() - started))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--active', type=Path, required=True)
    args = parser.parse_args()
    main(args.output, args.active)
