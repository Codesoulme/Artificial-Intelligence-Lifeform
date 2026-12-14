"""Within-prefix temporal counterfactuals. Changes are applied to temporary tensors only."""
from collections import defaultdict
from contextlib import contextmanager
from statistics import mean

import torch

from spora.generation_trace import marker


LAYERS = (7, 14, 21)
ARMS = ('clean', 'trace_key', 'trace_control', 'prompt_key', 'prompt_control', 'both_key', 'same', 'before')


def prefix_positions(prompt, tokens, case, tok):
    digits = {k: marker(tok, case[k]) for k in ('old', 'new', 'other')}
    if len(set(digits.values())) != 3:
        raise ValueError('Distinct single-token numbers required')
    for key in ('old', 'new'):
        if prompt.count(digits[key]) != 1:
            raise ValueError('Ambiguous time in original request')
    stop = {marker(tok, '</think>'), tok.eos_token_id}
    native = tokens[:next((i for i, t in enumerate(tokens) if t in stop), len(tokens))]
    if any(digits[k] not in native for k in ('old', 'new')):
        return None, 'missing_pair'
    # Take exactly the first mention of each number, never a generated final answer.
    last = max(native.index(digits[k]) for k in ('old', 'new'))
    prefix = native[:last+1]
    text = tok.decode(prefix, skip_special_tokens=False)
    if any(c in text for c in ('A', 'B', '<think>', '答案')) or digits['other'] in prefix:
        return None, 'label_or_distractor'
    if any(prefix.count(digits[k]) != 1 for k in ('old', 'new')):
        return None, 'repeated_value'
    return (prompt+prefix, {k: (prompt.index(digits[k]), len(prompt)+prefix.index(digits[k]))
                            for k in ('old', 'new')}, digits['other']), None


def arms(source, positions, other, key, suffix):
    control = 'new' if key == 'old' else 'old'
    q, t = positions[key]
    qc, tc = positions[control]
    if not (len({q, t, qc, tc}) == 4 and 0 <= min(q, qc) and max(q, qc) < min(t, tc)
            and max(t, tc) < len(source) and source[q] == source[t] and source[qc] == source[tc]
            and len({source[q], source[qc], other}) == 3):
        raise ValueError('Invalid counterfactual positions')
    rows = [source+suffix for _ in range(len(ARMS)+2*len(LAYERS))]
    for name, indices in [('trace_key', [t]), ('trace_control', [tc]), ('prompt_key', [q]),
                          ('prompt_control', [qc]), ('both_key', [q, t])]:
        for i in indices:
            rows[ARMS.index(name)][i] = other
    return rows, (t, tc)


def patch(output, index, positions):
    if output.ndim != 3 or output.shape[0] != len(ARMS)+2*len(LAYERS):
        raise ValueError('Unexpected activation shape')
    changed = output.clone()
    for j, pos in enumerate(positions):
        # The donor sees one edited digit. Each receiving row has the original text and
        # receives exactly one residual vector, after a single block at a single position.
        changed[len(ARMS)+2*index+j, pos] = output[1+j, pos]
    if index == 1:
        earlier = min(positions)-1
        changed[ARMS.index('before'), earlier] = output[1, earlier]
    return changed


@contextmanager
def transplant(model, positions):
    handles, seen = [], []
    def hook(index):
        def apply(module, inputs, output):
            seen.append(index)
            return patch(output, index, positions)
        return apply
    try:
        for index, number in enumerate(LAYERS):
            handles.append(model.model.layers[number-1].register_forward_hook(hook(index)))
        yield
        if seen != list(range(len(LAYERS))):
            raise ValueError('Unexpected patch order')
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def score(model, tok, case, parsed, key, reverse):
    source, positions, other = parsed
    time = '昨天' if key == 'old' else '今天'
    first, second = (case['other'], case[key]) if reverse else (case[key], case['other'])
    # Question, option mapping and readout cue are experimental inputs, not model text.
    suffix = tok.encode(f"\n\n再核对：{time}{case['query']} A.{first} B.{second}\n</think>\n\n答案：",
                        add_special_tokens=False)
    rows, locations = arms(source, positions, other, key, suffix)
    ids = torch.tensor(rows, device=model.device)
    labels = [marker(tok, c) for c in 'AB']
    with transplant(model, locations):
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    if not torch.isfinite(logits).all():
        raise ValueError('Nonfinite logits')
    if not all(torch.equal(logits[0], logits[ARMS.index(k)]) for k in ('same', 'before')):
        raise ValueError('Unedited or causally prior control drifted')
    names = [*ARMS, *(f'layer{n}_{k}' for n in LAYERS for k in ('key','control'))]
    margins = (logits[:, labels[0]] - logits[:, labels[1]]) * (-1 if reverse else 1)
    top = logits.argmax(-1).tolist()
    return dict(key=key, reverse=reverse, positions=list(locations),
                top_label='correct' if top[0] == labels[int(reverse)] else 'other' if top[0] in labels else 'outside',
                margins=dict(zip(names, margins.tolist(), strict=True)))


def summarize(cases):
    usable = [c for c in cases if c['rows']]
    rows = [r for c in usable for r in c['rows']]
    summary = dict(total=len(cases), usable=len(usable), probes=len(rows),
                   native_ended=sum(c['ended'] for c in cases),
                   native_answer=sum(c['answered'] for c in cases),
                   excluded=[(c['index'], c['reason']) for c in cases if not c['rows']])
    if not rows:
        return summary
    summary['top'] = {k: sum(r['top_label'] == k for r in rows) for k in ('correct','other','outside')}
    summary['clean_preferred'] = sum(r['margins']['clean'] > 0 for r in rows)
    summary['both_orders_correct'] = sum(all(r['margins']['clean'] > 0 for r in c['rows'] if r['key'] == key)
                                         for c in usable for key in ('old','new'))
    summary['effects'] = {}
    for arm in ('trace', 'prompt', *(f'layer{n}' for n in LAYERS)):
        frame_deltas = defaultdict(list)
        for c in usable:
            if {(r['key'], r['reverse']) for r in c['rows']} != {(k,b) for k in ('old','new') for b in (False,True)} or len(c['rows']) != 4:
                raise ValueError('Incomplete matched block')
            delta = mean(r['margins'][arm+'_control'] - r['margins'][arm+'_key'] for r in c['rows'])
            frame_deltas[c['frame']].append(delta)
        margins = [r['margins'] for r in rows]
        summary['effects'][arm] = dict(
            key_drop=mean(m['clean']-m[arm+'_key'] for m in margins),
            control_drop=mean(m['clean']-m[arm+'_control'] for m in margins),
            advantage=mean(m[arm+'_control']-m[arm+'_key'] for m in margins),
            positive_blocks=sum(v>0 for values in frame_deltas.values() for v in values),
            by_frame={str(f): mean(v) for f,v in frame_deltas.items()},
            key_flips=sum(m['clean']>0 and m[arm+'_key']<0 for m in margins),
            control_flips=sum(m['clean']>0 and m[arm+'_control']<0 for m in margins))
    summary['both_key_drop'] = mean(r['margins']['clean']-r['margins']['both_key'] for r in rows)
    return summary
