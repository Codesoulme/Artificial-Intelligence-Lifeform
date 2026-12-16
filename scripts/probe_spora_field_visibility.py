"""Frozen field positions with independently varied fields and crossed name order."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import re
import sys

from scripts import probe_spora_slot_evidence as prior

slots, torch, sha, read, save = prior.slots, prior.torch, prior.sha, prior.read, prior.save
SOURCE = slots.ROOT/'runs/research/spora-slot-evidence-v1-20261216'
PIN = 'f66e1354019bd240d2abf294d6aebd13ee48ae2e406e722902455550ab89dac7'
ROLES = ('登记者', '核对者', '保管者')
VIEWS = ('colon', 'mean', 'last', 'separator', 'question')
ITEMS = ('墨盒', '印章')
MODES = ('names', 'relative')
CAP = 2200*1024**2


def cases():
    for mode, item, names, role in product(MODES, ITEMS, ('甲乙', '乙甲'), ROLES):
        words = ('甲', '乙', '未注明') if mode == 'names' else ('前者', '后者', '未注明')
        prefix = f'陈述：{names[0]}和{names[1]}参与了{item}的盘点。'
        for values in product(words, repeat=3):
            fields = '，'.join(f'{key}：{v}' for key, v in zip(ROLES, values, strict=True))
            yield prefix+fields+f'。问题：谁是{item}的{role}？'


def unique_inputs(rows):
    counts = Counter(rows)
    if (len(rows) != 648 or len(counts) != 636
            or any(count != (2 if text.count('未注明') == 3 else 1) for text, count in counts.items())):
        raise ValueError('Unexpected overlap')
    index = {text: i for i, text in enumerate(counts)}
    return list(index), [index[text] for text in rows]


def locate(text, offsets):
    intro, fields, question = text.split('。')
    spans = list(re.finditer(r'([^，：]+)：([^，：]+)', fields))
    if tuple(m[1] for m in spans) != ROLES or '，'.join(m[0] for m in spans) != fields:
        raise ValueError('Unexpected field layout')
    match, = [m for m in spans if question.endswith(f'的{m[1]}？')]
    start, stop = (len(intro)+1+i for i in match.span(2))
    tokens = [i for i, (a, b) in enumerate(offsets) if a < stop and b > start]
    if not tokens or tokens[0] == 0 or tokens[-1]+1 >= len(offsets):
        raise ValueError('Incomplete field')
    left, right = tokens[0]-1, tokens[-1]+1
    if (offsets[left] != (start-1, start) or offsets[right] != (stop, stop+1)
            or set().union(*(set(range(*offsets[i])) for i in tokens)) != set(range(start, stop))
            or offsets[-1] != (len(text)-1, len(text))):
        raise ValueError('Field boundary crosses a token or has a gap')
    return left, right


def protocol(texts, controls):
    files = {Path(m.__file__).resolve() for name, m in list(sys.modules.items())
             if name.startswith(('scripts.', 'spora.')) and getattr(m, '__file__', None)}
    files.add(Path(__file__).resolve())
    for name in ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json'):
        files.add(slots.loader.MODEL/name)
    return dict(parent=PIN, backbone=slots.loader.WEIGHT_SHA, layer=slots.LAYER, cap=CAP,
                texts=slots.digest(repr(controls+texts).encode()), count=len(texts), controls=len(controls),
                files={p.relative_to(slots.ROOT).as_posix(): slots.digest(p.read_bytes().replace(b'\r\n', b'\n'))
                       for p in sorted(files)})


def history():
    saved = read(SOURCE/'result.json')
    folder = SOURCE/'capture'
    if (sha(SOURCE/'result.json') != PIN or sha(SOURCE/'plan.json') != saved['plan']
            or sha(folder/'manifest.json') != saved['manifest']
            or sha(folder/'features.pt') != read(folder/'manifest.json')['features']):
        raise ValueError('Changed evidence history')
    old = torch.load(folder/'features.pt', weights_only=True, map_location='cpu')
    return {text: old[text] for _, _, text, _ in list(prior.cases())[::23]}


@torch.inference_mode()
def extract(tokenizer, texts, controls):
    free, total = torch.cuda.mem_get_info()
    if free < CAP + 384*1024**2:
        raise MemoryError('Insufficient VRAM')
    torch.cuda.set_per_process_memory_fraction(CAP/total)
    depth = slots.LAYER+1
    layers = read(slots.loader.MODEL/'config.json')['num_hidden_layers']
    model = slots.loader.load_full_streamed(skip_replaced=tuple(range(depth, layers)), stage_embeddings=True)
    del model.model.layers[depth:]
    model.lm_head = torch.nn.Identity()
    result = []
    for text in [*controls, *texts]:
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        embeds = model.model.embed_tokens(torch.tensor([enc.input_ids])).to('cuda')
        hidden = model.model(inputs_embeds=embeds, output_hidden_states=True,
                             use_cache=False).hidden_states[slots.LAYER][0].float()
        if text in controls:
            indices = [slots.token_marker(enc.input_ids, p, tokenizer, text) for p in slots.markers(text, tokenizer)]
            if not torch.equal(slots.F.normalize(hidden[indices], dim=-1).cpu(), controls[text]):
                raise ValueError('Historical features drifted')
            continue
        left, right = locate(text, enc.offset_mapping)
        views = torch.stack([hidden[left], hidden[left+1:right].mean(0), hidden[right-1], hidden[right], hidden[-1]])
        result.append(slots.F.normalize(views, dim=-1).cpu())
    return torch.stack(result)


def compare(queries, references, relative):
    scores = queries.double() @ references.double().transpose(-1, -2)
    top = scores.topk(2, dim=-1)
    pred = top.indices[..., 0].masked_fill(top.values[..., 0] == top.values[..., 1], -1)
    words = torch.arange(3)
    people = torch.tensor([1, 0, 2]) if relative else words
    return dict(total=pred.numel(), ties=int((pred == -1).sum()),
                same_word=int((pred[..., :2] == words[:2]).sum()),
                same_person=int((pred[..., :2] == people[:2]).sum()),
                unknown=int((pred[..., 2] == 2).sum()),
                complete=int((pred == people).all(-1).sum()))


def evaluate(features):
    expected = (648, len(VIEWS))
    if (features.ndim != 3 or tuple(features.shape[:2]) != expected
            or not torch.isfinite(features).all()
            or not torch.allclose(features.norm(dim=-1), torch.ones_like(features[..., 0]), atol=1e-5)):
        raise ValueError('Expected complete normalized vectors')
    grid = features.reshape(2, 2, 2, 3, 3, 3, 3, len(VIEWS), -1)
    result = {}
    for mode, group in zip(MODES, grid, strict=True):
        result[mode] = {}
        for role_index, role in enumerate(ROLES):
            result[mode][role] = {}
            for view_index, view in enumerate(VIEWS):
                x = group[:, :, role_index, ..., view_index, :].movedim(2+role_index, -2)
                # Cross items in both directions. Only the second comparison reverses names.
                result[mode][role][view] = dict(
                    equal_pair=int((x[..., 0, :] == x[..., 1, :]).all(-1).sum()),
                    fixed=compare(x, x.flip(0), False),
                    swapped=compare(x, x.flip(0, 1), mode == 'relative'),
                )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--run', metavar='PLAN_SHA')
    action.add_argument('--verify', metavar='RESULT_SHA')
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows, controls = list(cases()), history()
    texts, indices = unique_inputs(rows)
    if set(texts).intersection(controls):
        raise ValueError('Duplicate text')
    tokenizer = slots.prior.review.audit.tokenizer()
    for text in texts:
        locate(text, tokenizer(text, add_special_tokens=False, return_offsets_mapping=True).offset_mapping)
    plan = dict(protocol(texts, list(controls)), rows=slots.digest(repr(rows).encode()))
    root = args.root
    path, data, output = root/'plan.json', root/'features.pt', root/'result.json'
    if args.prepare:
        root.mkdir(exist_ok=False)
        save(path, plan)
        print(sha(path), len(plan['files']))
        return
    if read(path) != plan:
        raise ValueError('Protocol mismatch')
    if args.run:
        if sha(path) != args.run or data.exists() or output.exists():
            raise ValueError('Invalid plan or occupied run')
        features = extract(tokenizer, texts, controls)
        peak = torch.cuda.max_memory_allocated()
        with data.open('xb') as stream:
            torch.save(features, stream)
    else:
        if sha(output) != args.verify or sha(data) != read(output)['features']:
            raise ValueError('Unverified result or features')
        features = torch.load(data, weights_only=True, map_location='cpu')
        peak = read(output)['peak']
    if not 0 < peak <= CAP:
        raise ValueError('Invalid memory record')
    if len(features) != len(texts):
        raise ValueError('Incorrect feature count')
    report = dict(plan=sha(path), features=sha(data), peak=peak, summary=evaluate(features[indices]),
                  synthetic=True, publishable=False)
    if args.run:
        save(output, report)
    elif read(output) != report:
        raise ValueError('Replay mismatch')
    print(sha(output), peak, report['summary'])


if __name__ == '__main__':
    main()
