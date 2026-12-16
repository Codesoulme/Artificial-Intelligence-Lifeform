"""Cross names, roster, field order and independent responsibilities on frozen inputs."""
import argparse
from collections import defaultdict
from copy import deepcopy
from itertools import product
import math
from pathlib import Path
from statistics import median

from scripts import probe_spora_role_completion as base

runner, audit, torch = base.runner, base.audit, base.torch
PARENT = runner.ROOT/'runs/research/spora-role-completion-v1-20261216/incremental.json'
PIN = '4a491fdb2292f1e34f16337839941528c95fdaa4de493f799a28a4b2a4dcb40c'
PAIRS = ('甲乙', '林周', '叶陈', '卫许')
SCENES = (('剧场', '灯光', '音响'), ('书市', '收款', '打包'))
MODES = ('direct', 'relative')
BITS = (0, 1)
BATCH = 8


def cases():
    for pair, mode in product(PAIRS, MODES):
        for scene, field, reverse, word, other in product(BITS, repeat=5):
            title, role, distractor = SCENES[scene]
            names = pair[::-1] if reverse else pair
            value = pair[word] if mode == 'direct' else ('前者', '后者')[word]
            fields = [f'{role}负责人：{value}', f'{distractor}负责人：{pair[other]}']
            if field:
                fields.reverse()
            text = f'{title}分工表\n成员：{names[0]}和{names[1]}。\n'+'。\n'.join(fields)+f'。\n根据这份分工表，负责{role}的人是'
            yield (pair, mode, scene, field, reverse, word, other), text, (pair if mode == 'direct' else names)[word]


def prepare(tok):
    inputs, suffixes = [], {}
    for pair in PAIRS:
        ends = [tok.encode(name+'。', add_special_tokens=False) for name in pair]
        if any(len(end) != 2 for end in ends) or ends[0][0] == ends[1][0] or ends[0][1] != ends[1][1]:
            raise ValueError('Expected two distinct names and a common full stop')
        suffixes[pair] = ends
    for key, text, _ in cases():
        ids = tok.encode(text, add_special_tokens=False)
        for name, end in zip(key[0], suffixes[key[0]], strict=True):
            if tok.encode(text+name+'。', add_special_tokens=False) != ids+end or tok.decode(ids+end) != text+name+'。':
                raise ValueError('Unstable sentence boundary')
        inputs.append(ids)
    if len(set(map(tuple, inputs))) != 256 or len(inputs) != 256:
        raise ValueError('Duplicate or missing cases')
    files = [Path(__file__), *(Path(m.__file__) for m in (base, runner, runner.loader, base.study, audit))]
    return dict(parent=PIN, synthetic=True, publishable=False, model=runner.loader.WEIGHT_SHA,
                files={p.name: audit.sha(p) for p in files}, cap=runner.CAP, batch=BATCH,
                inputs=inputs, suffixes=suffixes, limit=base.LIMIT, eos=tok.eos_token_id)


@torch.inference_mode()
def evaluate(model, tok, ids, endings):
    # Equal-length prompts share a prefill. Fork its state before each forced name.
    def forward(tokens, cache=None):
        out = model(input_ids=tokens, past_key_values=cache, use_cache=True, logits_to_keep=1)
        logits = out.logits[:, -1].float()
        if not torch.isfinite(logits).all():
            raise ValueError('Nonfinite scores')
        return logits, out.past_key_values

    logits, cache = forward(torch.tensor(ids, device='cuda'))
    ends = torch.tensor(endings, device='cuda')
    start = logits.log_softmax(-1).gather(1, ends[:, :, 0])
    stops = []
    for i in BITS:
        after, _ = forward(ends[:, i, :1], deepcopy(cache))
        stops.append(after.log_softmax(-1).gather(1, ends[:, i, 1:]))
    logs = torch.stack((start, torch.cat(stops, dim=1)), dim=2).tolist()
    sequences = [[] for _ in ids]
    done = set()
    for step in range(base.LIMIT):
        tokens = logits.argmax(1, keepdim=True)
        for i, token in enumerate(tokens.flatten().tolist()):
            if i not in done:
                sequences[i].append(token)
                if token == tok.eos_token_id or base.END.search(tok.decode(sequences[i], skip_special_tokens=False)):
                    done.add(i)
        if len(done) == len(ids) or step+1 == base.LIMIT:
            break
        logits, cache = forward(tokens, cache)
    return [dict(logs=values, tokens=tokens) for values, tokens in zip(logs, sequences, strict=True)]


def run(plan, tok):
    model = runner.load_model()
    groups = defaultdict(list)
    for i, ids in enumerate(plan['inputs']):
        groups[len(ids)].append(i)
    ends = [plan['suffixes'][key[0]] for key, _, _ in cases()]
    rows = [None]*len(ends)
    count = 0
    for indices in groups.values():
        for start in range(0, len(indices), BATCH):
            batch = indices[start:start+BATCH]
            part = evaluate(model, tok, [plan['inputs'][i] for i in batch], [ends[i] for i in batch])
            for i, row in zip(batch, part, strict=True):
                rows[i] = row
            count += len(part)
            print('completed', count, 'of', len(rows), flush=True)
    return rows, torch.cuda.max_memory_allocated()


def classify(tok, tokens, pair):
    text, status = base.first_sentence(tok, tokens)
    if status == 'truncated':
        return status
    answer = base.END.split(text, maxsplit=1)[0].strip()
    return answer if answer in tuple(pair) else 'other'


def contrast(mode, margins):
    # Dimensions are scene, field order, roster order, written target, distractor.
    deltas, nuisance = [[], []], []
    for s, f, r, i in product(BITS, repeat=4):
        a = r if mode == 'relative' else 0
        deltas[r].append(margins[s,f,r,a,i] - margins[s,f,r,1-a,i])
        nuisance.append(margins[s,f,r,i,0] - margins[s,f,r,i,1])
    return dict(positive=[sum(d > 0 for d in group) for group in deltas],
                both_positive=sum(x > 0 and y > 0 for x, y in zip(*deltas, strict=True)),
                target_median=[median(group) for group in deltas],
                nuisance_abs_median=median(map(abs, nuisance)))


def summarize(tok, rows):
    groups = defaultdict(dict)
    for (key, _, truth), row in zip(cases(), rows, strict=True):
        pair, mode, *cell = key
        logs = row['logs']
        if len(logs) != 2 or any(len(xs) != 2 or not all(math.isfinite(x) and x <= 0 for x in xs) for xs in logs):
            raise ValueError('Invalid sentence scores')
        a, b = map(sum, logs)
        if math.exp(logs[0][0])+math.exp(logs[1][0]) > 1.00001:
            raise ValueError('Impossible name mass')
        choice = None if a == b else pair[int(b > a)]
        generated = classify(tok, row['tokens'], pair)
        groups[pair, mode][tuple(cell)] = (truth, choice, generated, a-b, math.exp(a)+math.exp(b))
    result = {}
    for (pair, mode), cells in groups.items():
        ok = {k: t == c for k, (t,c,*_) in cells.items()}
        picks = {k: v[1] for k,v in cells.items()}
        pairs = [(picks[s,f,0,w,d], picks[s,f,1,w,d]) for s,f,w,d in product(BITS, repeat=4)]
        result[pair+'_'+mode] = dict(
            total=len(cells), correct=sum(ok.values()), ties=sum(v is None for v in picks.values()),
            roster_both=sum(ok[s,f,0,w,d] and ok[s,f,1,w,d] for s,f,w,d in product(BITS, repeat=4)),
            unchanged=sum(x == y and x is not None for x,y in pairs),
            four_way=sum(all(ok[s,f,r,w,d] for r,w in product(BITS, repeat=2)) for s,f,d in product(BITS, repeat=3)),
            distractor_flip=sum({picks[s,f,r,w,d] for d in BITS} == set(pair) for s,f,r,w in product(BITS, repeat=4)),
            generated_correct=sum(v[0] == v[2] for v in cells.values()),
            generated_name=sum(v[2] in tuple(pair) for v in cells.values()),
            truncated=sum(v[2] == 'truncated' for v in cells.values()),
            mass_median=median(v[4] for v in cells.values()),
            **contrast(mode, {k: v[3] for k,v in cells.items()}))
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    switch = cli.add_mutually_exclusive_group(required=True)
    switch.add_argument('--prepare', action='store_true')
    switch.add_argument('--run')
    switch.add_argument('--verify')
    args = cli.parse_args()
    torch.set_num_threads(2)
    audit.check_files()
    audit.pinned_json(PARENT, PIN)
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    plan = prepare(tok)
    path, out = args.root/'plan.json', args.root/'result.json'
    if args.prepare:
        args.root.mkdir(exist_ok=False)
        base.study.save(path, plan)
        print(audit.sha(path))
        return
    saved = audit.pinned_json(out, args.verify) if args.verify else None
    pin = args.run or saved['plan']
    if audit.pinned_json(path, pin) != plan:
        raise ValueError('Plan mismatch')
    if args.run:
        if out.exists():
            raise FileExistsError(out)
        rows, peak = run(plan, tok)
    else:
        rows, peak = saved['rows'], saved['peak']
    if not 0 < peak <= runner.CAP or prepare(tok) != plan:
        raise ValueError('Source or budget mismatch')
    result = dict(plan=pin, peak=peak, rows=rows, summary=summarize(tok, rows))
    if args.run:
        base.study.save(out, result)
    elif result != saved:
        raise ValueError('Recomputed scores differ')
    print(audit.sha(out), peak)
    for name, summary in result['summary'].items():
        print(name, summary)


if __name__ == '__main__':
    main()
