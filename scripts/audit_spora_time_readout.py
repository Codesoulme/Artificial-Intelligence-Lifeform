"""Separate answer truncation from time binding; never change the runtime prompt."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_time_answers as short

audit, torch = short.audit, short.torch
PREVIOUS = ROOT/'runs/research/spora-time-answers-v1-20261214.json'
PIN = '4c09ece6bcbdebbf4f505b1b3e46cbb49326d47f443860bc080760f0a44ac292'
EXTRA = 48
STEMS = {
    'dev': ('小敏用的是', '小文在', '小齐在', '小余坐在第'),
    'fresh': ('小林乘坐的是', '小苏住在', '小叶在第', '小萍使用的是'),
}
# Completely new subjects and relations. Each swap keeps the query fixed.
TRANSFER = (
    ('小冬去了{n}号考场', '小冬去了几号考场？', '小冬去了', '493'),
    ('小雨排在第{n}位', '小雨排在第几位？', '小雨排在第', '861'),
    ('小宁领到{n}号球衣', '小宁领到几号球衣？', '小宁领到的是', '275'),
    ('小言从{n}号出口离开', '小言从几号出口离开？', '小言从', '649'),
)


def transfer():
    for frame, (template, query, stem, digits) in enumerate(TRANSFER):
        for rotation in range(3):
            old, new, other = digits[rotation:]+digits[:rotation]
            facts = ('昨天'+template.format(n=old), '今天'+template.format(n=new))
            for mode, pair in [('forward', facts), ('reverse', facts[::-1])]:
                for key, day in short.TIMES.items():
                    question = '，'.join(pair)+'。'+day+query
                    values = [old,new,other] if key == 'old' else [new,old,other]
                    yield dict(split='transfer', frame=frame, rotation=rotation, mode=mode,
                               key=key, values=values, question=question), stem


def cues(spec, stem):
    if re.search(r'\d|昨天|今天', stem):
        raise ValueError('Stem should be independent of time and values')
    return {'neutral': stem, 'dated': short.TIMES[spec['key']]+stem}


def inputs(tok):
    prev = audit.pinned_json(PREVIOUS, PIN)
    if prev['bindings'] != short.bindings():
        raise ValueError('Changed earlier probe')
    specs = short.prompts(tok, short.original.inputs(short.SOURCE, short.CAPTURE, tok))
    for spec, row in zip(specs, prev['rows'], strict=True):
        if (spec != row['spec'] or short.assess(spec, row['output'], tok) != row['assessment']):
            raise ValueError('Changed prior input or assessment')
        yield spec, cues(spec, STEMS[spec['split']][spec['frame']]), row['output']['tokens']
    for spec, stem in transfer():
        text = audit.render_chat_text(tok, [dict(role='user', content=spec['question'])])
        ids = tok.encode(text, add_special_tokens=False)+tok.encode('</think>\n\n', add_special_tokens=False)
        labels = [short.marker(tok, d) for d in spec['values']]
        if [ids.count(d) for d in labels] != [1, 1, 0]:
            raise ValueError('Unexpected numbers')
        spec.update(ids=ids, labels=labels, inserted=0)
        yield spec, cues(spec, stem), None


def batch(ids, pad, device):
    width = max(map(len, ids))
    tokens = [[pad]*(width-len(x))+x for x in ids]
    mask = [[0]*(width-len(x))+[1]*len(x) for x in ids]
    return torch.tensor(tokens, device=device), torch.tensor(mask, device=device)


@torch.inference_mode()
def run(model, tok, plans):
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    rows = [dict(prediction={}, tail=[]) for _ in plans]
    pairs = [(i, name, s['ids']+tok.encode(text, add_special_tokens=False))
             for i, (s, variants, _) in enumerate(plans) for name, text in variants.items()]
    for offset in range(0, len(pairs), 16):
        part = pairs[offset:offset+16]
        ids, mask = batch([x[2] for x in part], pad, model.device)
        positions = (mask.cumsum(-1)-1).clamp_min(0)
        logits = model(input_ids=ids, attention_mask=mask, position_ids=positions,
                       use_cache=False, logits_to_keep=1).logits[:, -1].float()
        if not torch.isfinite(logits).all():
            raise ValueError('Nonfinite score')
        for (i, name, _), winner in zip(part, logits.argmax(-1).tolist(), strict=True):
            rows[i]['prediction'][name] = winner
    print('unrestricted next-token predictions', len(pairs), flush=True)
    pending = [(i, s['ids']+tokens) for i, (s, _, tokens) in enumerate(plans)
               if tokens and tokens[-1] != tok.eos_token_id]
    for offset in range(0, len(pending), short.BATCH):
        part = pending[offset:offset+short.BATCH]
        ids, mask = batch([x for _, x in part], pad, model.device)
        result = model.generate(input_ids=ids, attention_mask=mask, pad_token_id=pad,
                                eos_token_id=tok.eos_token_id, max_new_tokens=EXTRA,
                                do_sample=False, num_beams=1, repetition_penalty=1.)
        for (i, _), tokens in zip(part, result[:,ids.shape[1]:].tolist(), strict=True):
            if tok.eos_token_id in tokens:
                stop = tokens.index(tok.eos_token_id)+1
                if any(t != pad for t in tokens[stop:]):
                    raise ValueError('Invalid padding')
                tokens = tokens[:stop]
            rows[i]['tail'] = tokens
        print('continued', offset+len(part), '/', len(pending), flush=True)
    return rows


def continuation(tok, original, tail):
    eos = tok.eos_token_id
    needs_tail = bool(original and original[-1] != eos)
    if needs_tail != bool(tail) or not isinstance(tail, list):
        raise ValueError('Unexpected missing or added continuation')
    if original is None:
        return None
    if tail and (len(original) != short.LIMIT or len(tail) > EXTRA or eos in tail[:-1]
                 or (tail[-1] != eos and len(tail) != EXTRA)
                 or any(type(t) is not int or not 0 <= t < len(tok) for t in tail)):
        raise ValueError('Invalid continuation')
    ids = original+tail
    ended = ids[-1] == eos
    return tok.decode(ids[:-1] if ended else ids, skip_special_tokens=False), ended


def summarize(tok, plans, rows):
    counts, blocks, longer = defaultdict(Counter), defaultdict(dict), defaultdict(Counter)
    for (spec, variants, original), row in zip(plans, rows, strict=True):
        split, mode = spec['split'], spec['mode']
        if set(row['prediction']) != set(variants):
            raise ValueError('Changed cue conditions')
        for name, winner in row['prediction'].items():
            if type(winner) is not int or not 0 <= winner < len(tok):
                raise ValueError('Invalid prediction')
            labels = spec['labels']
            category = ('target','opposite','distractor')[labels.index(winner)] if winner in labels else 'outside'
            counts[f'{split}_{name}_{mode}'].update(['total', category])
            block = blocks[split, name, spec['frame'], spec['rotation']]
            slot = (mode, spec['key'])
            if slot in block:
                raise ValueError('Duplicate query')
            block[slot] = category == 'target'
        result = continuation(tok, original, row['tail'])
        if result is not None:
            text, ended = result
            c = longer[f'{split}_{mode}']
            c.update(['total', short.number_result(text, ended, spec['key'], spec['values'])])
            c['continued'] += int(bool(row['tail']))
            c['extra_boundary'] += int('</think>' in text or '<think>' in text)
    paired = defaultdict(Counter)
    for (split, name, frame, rotation), block in blocks.items():
        modes = ['direct', 'fragment'] if split == 'dev' else ['forward', 'reverse']
        if split == 'dev' and (frame, rotation) == (0, 1):
            modes = ['direct']
        if set(block) != {(m,k) for m in modes for k in short.TIMES}:
            raise ValueError('Incomplete time block')
        if len(modes) == 2:
            p = paired[f'{split}_{name}']
            p['total'] += 1
            p['all_four'] += int(all(block.values()))
    required = {'dev': (11, 9), 'fresh': (12, 10), 'transfer': (12, 10)}
    if len(plans) != 142 or any(paired[f'{s}_{n}']['total'] != total for s, (total, _) in required.items()
                                for n in ('dated','neutral')):
        raise ValueError('Changed population')
    qualified = all(paired[f'{s}_{n}']['all_four'] >= minimum for s, (_, minimum) in required.items()
                    for n in ('neutral','dated'))
    return dict(cloze=dict(counts), groups=dict(paired), extended=dict(longer), cloze_qualified=qualified)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--verify', metavar='SHA256')
    args = parser.parse_args()
    if not args.verify and args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    torch.set_num_threads(2)
    bound = dict(previous=PIN, script=audit.sha(Path(__file__)), synthetic=True, publishable=False,
                 model=audit.WEIGHT_SHA, extra=EXTRA, forced_close=True)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    plans = list(inputs(tok))
    bound['inputs'] = audit.digest(audit.canonical(plans).encode('utf-8'))
    if args.verify:
        obj = audit.pinned_json(args.output, args.verify)
        if (audit.canonical(bound) != audit.canonical(obj['bindings']) or
                audit.canonical(summarize(tok, plans, obj['rows'])) != audit.canonical(obj['summary'])):
            raise ValueError('Changed source, plan or score')
        print('Verified cohort, continuations and counts; no new inference')
    else:
        audit.configure_cuda_reduction_precision()
        model = audit.transformers.AutoModelForCausalLM.from_pretrained(
            audit.MODEL, local_files_only=True, trust_remote_code=False, dtype=torch.float16,
            attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
        rows = run(model, tok, plans)
        audit.check_files()
        if audit.sha(Path(__file__)) != bound['script'] or audit.sha(PREVIOUS) != PIN:
            raise ValueError('Probe or previous report changed')
        obj = dict(bindings=bound, rows=rows, summary=summarize(tok, plans, rows),
                   seconds=time.perf_counter()-started, peak=torch.cuda.max_memory_allocated())
        short.save(args.output, obj)
        print(audit.sha(args.output))
    print(json.dumps(obj['summary']))


if __name__ == '__main__':
    main()
