"""Paired short continuations for a frozen temporal probe. No training or profile I/O."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_time_trace as original
from scripts.capture_spora_time_traces import save
from spora.generation_trace import marker

audit = original.audit
torch = audit.torch
CAPTURE = 'c48488361a8cc00dd4abb0960119a3c4da0d9e9612fc6cd0f28cbe0044b7ecc7'
SOURCE = ROOT/'runs/research/spora-time-trace-v1-20261214'
LIMIT = 24
BATCH = 8
TIMES = {'old': '昨天', 'new': '今天'}
FRESH = (
    ('小林乘坐{n}路公交车', '小林乘坐几路公交车？', '157'),
    ('小苏住在{n}号楼', '小苏住在几号楼？', '638'),
    ('小叶在第{n}组', '小叶在第几组？', '294'),
    ('小萍使用{n}号电脑', '小萍使用几号电脑？', '853'),
)


def fresh_cases():
    for frame, (template, query, digits) in enumerate(FRESH):
        for rotation in range(3):
            old, new, other = digits[rotation:]+digits[:rotation]
            facts = [day+template.format(n=digit) for day, digit in zip(TIMES.values(), (old, new), strict=True)]
            for mode, ordered in [('forward', facts), ('reverse', facts[::-1])]:
                yield dict(frame=frame, rotation=rotation, old=old, new=new, other=other, query=query), mode, '，'.join(ordered)+'。'


def prompts(tok, plans):
    def pair(case, split, mode, facts, fragment=()):
        for key, day in TIMES.items():
            question = facts+day+case['query']
            messages = [dict(role='user', content=question)]
            base = tok.encode(audit.render_chat_text(tok, messages), add_special_tokens=False)
            # Both arms close the scratch section externally. Only the inserted
            # fragment comes from the earlier, different sorting request.
            ids = base+list(fragment)+tok.encode('</think>\n\n', add_special_tokens=False)
            values = [case[key], case['new' if key == 'old' else 'old'], case['other']]
            labels = [marker(tok, v) for v in values]
            if len(set(labels)) != 3 or any(base.count(d) != n for d, n in zip(labels, (1,1,0), strict=True)):
                raise ValueError('Unexpected numeric cue in question')
            yield dict(split=split, frame=case['frame'], rotation=case['rotation'], key=key, mode=mode,
                       question=question, values=values, labels=labels, ids=ids, inserted=len(fragment))

    for case, start, _, parsed, _ in plans:
        facts, suffix, rest = case['request']['question'].partition('请按时间整理这两条记录。')
        if not suffix or rest:
            raise ValueError('Unexpected source instruction')
        yield from pair(case, 'dev', 'direct', facts)
        if parsed:
            fragment = parsed[0][len(start['prompt']):]
            yield from pair(case, 'dev', 'fragment', facts, fragment)
    for case, mode, facts in fresh_cases():
        yield from pair(case, 'fresh', mode, facts)


def number_result(text, ended, key, values):
    # Numeric agreement only. Do not count incomplete, multi-number, opposite-day
    # or negative statements as a single affirmative answer.
    if not ended:
        return 'truncated'
    numbers = re.findall(r'\d+|[零〇一二三四五六七八九十百千万两]+', text)
    if not numbers:
        return 'no_number'
    opposite = TIMES['new' if key == 'old' else 'old']
    if len(numbers) != 1 or opposite in text or re.search(r'[不没未非否无?？]|可能|也许|猜|<|>', text):
        return 'ambiguous'
    value = numbers[0].translate(str.maketrans('零一二三四五六七八九两', '01234567892'))
    return ('target', 'opposite', 'distractor')[values.index(value)] if value in values else 'other'


def assess(spec, output, tok):
    ids = output['tokens']
    if (not 1 <= len(ids) <= LIMIT or any(type(i) is not int or not 0 <= i < len(tok) for i in ids)
            or tok.eos_token_id in ids[:-1] or (len(ids) < LIMIT and ids[-1] != tok.eos_token_id)):
        raise ValueError('Unexpected continuation boundary')
    ended = ids[-1] == tok.eos_token_id
    text = tok.decode(ids[:-1] if ended else ids, skip_special_tokens=False)
    probs = output['first_probabilities']
    if (len(probs) != 3 or not all(math.isfinite(p) and 0 <= p <= 1 for p in probs)
            or sum(probs) > 1.00001 or (ids[0] in spec['labels'] and probs[spec['labels'].index(ids[0])] < max(probs))):
        raise ValueError('Invalid first-token distribution')
    return dict(text=text, result=number_result(text, ended, spec['key'], spec['values']),
                first_digit=tok.decode([ids[0]], skip_special_tokens=False) in '0123456789' and
                ids[0] in {marker(tok, d) for d in '0123456789'}, first_target=ids[0] == spec['labels'][0],
                relative_target=probs[0] > max(probs[1:]))


def summarize(rows):
    modes, blocks = defaultdict(Counter), defaultdict(dict)
    for row in rows:
        s, a = row['spec'], row['assessment']
        tag = s['split']+'_'+s['mode']
        counts = modes[tag]
        counts.update(['total', a['result']])
        for metric in ('first_digit', 'first_target', 'relative_target'):
            counts[metric] += int(a[metric])
        group = blocks[s['split'], s['frame'], s['rotation']]
        slot = (s['mode'], s['key'])
        if slot in group:
            raise ValueError('Repeated time query')
        group[slot] = a['result'] == 'target'
    paired = Counter()
    for (split, _, _), group in blocks.items():
        expected = ['forward', 'reverse'] if split == 'fresh' else ['direct']
        if split == 'dev' and any(m == 'fragment' for m, _ in group):
            expected.append('fragment')
        if set(group) != {(mode, k) for mode in expected for k in TIMES}:
            raise ValueError('Incomplete paired block')
        for mode in expected:
            modes[split+'_'+mode]['both_days'] += int(all(group[mode, k] for k in TIMES))
        if len(expected) == 2:
            paired[split+'_blocks'] += 1
            paired[split+'_all_four'] += int(all(group.values()))
            for k in TIMES:
                left, right = (group[m, k] for m in expected)
                paired[split+'_left_only'] += int(left and not right)
                paired[split+'_right_only'] += int(right and not left)
    if paired['fresh_blocks'] != 12 or paired['dev_blocks'] != 11 or len(rows) != 94:
        raise ValueError('Changed cohort')
    # This gate qualifies the measurement interface, never an individual or a release.
    ready = paired['fresh_all_four'] >= 10 and paired['dev_all_four'] >= 9
    return dict(modes=dict(modes), pairs=paired, numeric_gate=ready)


@torch.inference_mode()
def decode(model, tok, specs):
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    width = max(len(s['ids']) for s in specs)
    ids = torch.tensor([[pad]*(width-len(s['ids']))+s['ids'] for s in specs], device=model.device)
    attention = torch.tensor([[0]*(width-len(s['ids']))+[1]*len(s['ids']) for s in specs], device=model.device)
    result = model.generate(input_ids=ids, attention_mask=attention, max_new_tokens=LIMIT, pad_token_id=pad,
                            eos_token_id=tok.eos_token_id, do_sample=False, num_beams=1, repetition_penalty=1.,
                            return_dict_in_generate=True, output_logits=True)
    first = result.logits[0].float()
    if not torch.isfinite(first).all() or not torch.equal(first.argmax(-1), result.sequences[:,width]):
        raise ValueError('First-token score disagrees with generation')
    probs = first.softmax(-1)
    rows = []
    for i, s in enumerate(specs):
        tokens = result.sequences[i,width:].tolist()
        if tok.eos_token_id in tokens:
            stop = tokens.index(tok.eos_token_id)+1
            if any(v != pad for v in tokens[stop:]):
                raise ValueError('Non-padding after stop')
            tokens = tokens[:stop]
        output = dict(tokens=tokens, first_probabilities=probs[i,s['labels']].tolist())
        rows.append(dict(spec=s, output=output, assessment=assess(s, output, tok)))
    return rows


def bindings():
    paths = [Path(__file__), Path(original.__file__), Path(original.study.__file__),
             ROOT/'spora/chat_template_text.py']
    return dict(capture=CAPTURE, model=audit.WEIGHT_SHA, synthetic=True, publishable=False,
                limit=LIMIT, batch=BATCH, forced_close=True,
                sources={p.relative_to(ROOT).as_posix(): audit.sha(p) for p in paths})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--verify', metavar='SHA256')
    args = parser.parse_args()
    if not args.verify and args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    torch.set_num_threads(2)
    bound = bindings()
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    specs = list(prompts(tok, original.inputs(SOURCE, CAPTURE, tok)))
    if args.verify:
        obj = audit.pinned_json(args.output, args.verify)
        if audit.canonical(bound) != audit.canonical(obj['bindings']):
            raise ValueError('Changed sources or policy')
        for s, row in zip(specs, obj['rows'], strict=True):
            if (audit.canonical(s) != audit.canonical(row['spec']) or
                    audit.canonical(assess(s, row['output'], tok)) != audit.canonical(row['assessment'])):
                raise ValueError('Changed prompt or answer classification')
        if audit.canonical(summarize(obj['rows'])) != audit.canonical(obj['summary']):
            raise ValueError('Changed summary')
        print('Verified inputs, decoded tokens and counts; no new inference')
    else:
        audit.configure_cuda_reduction_precision()
        model = audit.transformers.AutoModelForCausalLM.from_pretrained(
            audit.MODEL, local_files_only=True, trust_remote_code=False, torch_dtype=torch.float16,
            attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
        rows = []
        for i in range(0, len(specs), BATCH):
            rows.extend(decode(model, tok, specs[i:i+BATCH]))
            print('decoded', len(rows), '/', len(specs), flush=True)
        audit.check_files()
        if bound != bindings():
            raise ValueError('Sources changed during generation')
        obj = dict(bindings=bound, rows=rows, summary=summarize(rows), seconds=time.perf_counter()-started,
                   peak=torch.cuda.max_memory_allocated())
        save(args.output, obj)
        print(audit.sha(args.output))
    print(json.dumps(obj['summary']))


if __name__ == '__main__':
    main()
