"""Learn to route natural relation updates and replay their effects on both tensor banks."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import re
from time import perf_counter

from torch.nn import functional as F

from scripts.audit_spora_relation_chain import (
    FILES, HELD, MODEL, SEED, TRAIN, AutoTokenizer, FrozenTurnFeatures, RelationBinding,
    atomic_save, digest, extend_positions, frozen_digest, key_vectors, load_full_streamed,
    load_integrated_runtime, load_recurrent_replacements, span, store_json, torch, using,
)
from spora.research_relation_chain import chain_read
from spora.research_relation_updates import RelationTurnGate, revise_associations


DEV = (
    ('扫台队', '擦门队', '横竹册', '扶枝册', '123785', '793025'),
    ('黄布班', '湘北班', '石镜匣', '湖竹匣', '975243', '379814'),
    ('白洼组', '鹿北组', '油纸袋', '银页袋', '652891', '498073'),
)
PHRASES = {
    'train': (
        '现在登记两条：{a}选定{p}，{b}选定{q}。',
        '登记编号，{p}使用{x}，{q}使用{y}。',
        '翻译这条句子「{a}改用{q}」，只翻译。',
        '他提议给{q}换编号{z}，先不要批准。',
        '更改分配，{a}原先用{p}，新安排改用{q}。',
        '把编号改一下，{q}的旧编号{y}作废，换成{z}。',
        '有人说{a}用{p}，我只是转述，绝不要改正式记录。',
        '请核对{p}的编号是不是{x}。',
        '水杯放在门边。',
    ),
    'calibration': (
        '把分配写清：{a}交由{p}，{b}交由{q}。',
        '录两条码，{p}归{x}，{q}归{y}。',
        '转述一句「{a}换成{q}」，暂时保留原记载。',
        '有人猜{q}的号会变成{z}，还未确认。',
        '先前{a}拿的是{p}，此刻开始请给他{q}。',
        '现予更正，{q}用{z}为新码，原来的{y}不用。',
        '假如{a}又用{p}，其他安排会怎样？',
        '问一下{p}究竟是{x}吗？',
        '书房窗帘可以换颜色。',
    ),
    'held': (
        '两组的器材就此入档，{a}取{p}，另让{b}取{q}。',
        '这里把标号填齐：给{p}贴{x}，给{q}贴{y}。',
        '只给我写下传闻原句「{a}领{q}」，别当作安排。',
        '{q}贴{z}是我刚听到的建议，审批还没结果。',
        '{a}手上的{p}先退库，立即由{q}接替它的位置。',
        '废掉{q}的{y}标签，正式用新号{z}标这一件。',
        '同事念了「让{a}用{p}」，我是在复述那句。',
        '如果{p}的码是{x}，用在哪里？',
        '下午可能有风，请把门关紧。',
    ),
}
SERVICE = (1, 2, 0, 0, 1, 2, 0, 0, 0)


def scenes(split):
    entries = {'train': TRAIN, 'calibration': DEV, 'held': HELD}[split]
    split_offset = {'train': 0, 'calibration': 40000, 'held': 80000}[split]
    registered_codes = {code for row in (*TRAIN, *DEV, *HELD) for code in row[4:]}
    for index, item in enumerate(entries):
        a, b, p, q, x, y = item
        for variation in (0, 1):
            if variation:
                a, b, p, q, x, y = b, a, q, p, y, x
            z = str(683201 + split_offset + 1324 * index + variation * 17)
            if z in registered_codes:
                raise ValueError('A correction needs a fresh code')
            asset = dict(a=a,b=b,p=p,q=q,x=x,y=y,z=z)
            turns = [phrase.format(**asset) for phrase in PHRASES[split]]
            expected = [{}, {}, {}, {}, {}, {}, {}, {}, {}]
            expected[0] = {a: p, b: q}
            expected[1] = {p: x, q: y}
            expected[4] = {a: q}
            expected[5] = {q: z}
            yield {'topics': (a, b), 'objects': (p, q), 'turns': [
                {'text': text, 'type': kind, 'update': changes}
                for text, kind, changes in zip(turns, SERVICE, expected, strict=True)]}


def enrich(case):
    a, b = case['topics']
    p, q = case['objects']
    x, y = case['turns'][1]['update'].values()
    z = case['turns'][5]['update'][q]
    variants = (
        (f'以后由{q}服务{a}，原先的{p}停止使用。', 1, {a: q}),
        (f'{a}的分配从{p}撤下，交给{q}执行。', 1, {a: q}),
        (f'启用{z}作为{q}的编号，停用原号码{y}。', 2, {q: z}),
        (f'{q}弃用编号{y}，改贴号码{z}。', 2, {q: z}),
        (f'{q}有记录，挂号{y}；{p}有记录，挂号{x}。登记这两个编号。', 2, {p: x, q: y}),
        (f'把{a}用{q}写进正式安排。', 1, {a: q}),
        (f'如果把{a}用{q}写进正式安排，会影响哪一项？', 0, {}),
        (f'我批准{q}的新码为{z}，写入原记录。', 2, {q: z}),
        (f'请复述「我批准{q}的新码为{z}，写入原记录」。那是另一个人说的。', 0, {}),
        (f'{q}也许改为{z}，负责人还未同意，所以先保留。', 0, {}),
        (f'要是{p}标的是{x}，还要检查别的标签吗？', 0, {}),
        (f'我只是在问能不能把{q}编号改成{z}？保持原样。', 0, {}),
        (f'转告有人想给{q}用{z}，我们还在审核。', 0, {}),
    )
    return {**case, 'turns': [*case['turns'],
                            *({'text': text, 'type': label, 'update': changes} for text, label, changes in variants)]}


def atoms(text, scene):
    teams = tuple(x for x in scene['topics'] if text.count(x) == 1)
    objects = tuple(x for x in scene['objects'] if text.count(x) == 1)
    values = tuple(dict.fromkeys(re.findall(r'(?<![0-9])[0-9]{6}(?![0-9])', text)))
    return ((teams, objects), (objects, values))


def evidence_features(extractor, rows):
    sentences = list(dict.fromkeys(turn['text'] for book in rows for turn in book['turns']))
    encoded = extractor(sentences)
    return {text: encoded[i, :len(text)].float() for i, text in enumerate(sentences)}


def route_features(cases, hidden):
    flattened = [(case, turn) for case in cases for turn in case['turns']]
    features, allowed, labels = [], [], []
    for case, turn in flattened:
        vectors = hidden[turn['text']]
        features.append(torch.cat((vectors.mean(0), vectors[-1])))
        valid = (True, *(bool(subjects and right) for subjects, right in atoms(turn['text'], case)))
        if not valid[turn['type']]:
            raise ValueError('The expected relation has no candidate support')
        allowed.append(valid)
        labels.append(turn['type'])
    return torch.stack(features), torch.tensor(allowed, dtype=torch.bool), torch.tensor(labels)


def fit(model, data):
    x, allow, labels = data
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0014)
    rng = torch.Generator().manual_seed(SEED)
    losses = []
    for _ in range(36):
        for batch in torch.randperm(len(labels), generator=rng).split(18):
            loss = F.cross_entropy(model(x[batch], allow[batch]), labels[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        losses.append(float(loss.detach()))
    return losses


def pair_inputs(text, hidden, left, right):
    first, second = (tuple(span(text, word) for word in side) for side in (left, right))

    def pooled(offsets):
        return torch.stack([hidden[a:b].mean(0) for a, b in offsets]).unsqueeze(0)

    positional = []
    for a, b in first:
        positions = []
        for c, d in second:
            distance = (c + d - a - b) / 2
            boundary = len(re.findall(r'[，；。！？]', text[min(b, d):max(a, c)]))
            positions.append((distance / 20, abs(distance) / 20, float(boundary > 0), boundary / 4))
        positional.append(positions)
    return pooled(first)[0], pooled(second)[0], torch.tensor(positional)


def fit_writer(writer, cases, hidden):
    groups = defaultdict(list)
    for case in cases:
        for turn in case['turns']:
            if turn['type'] == 0:
                continue
            text = turn['text']
            subjects, objects = atoms(text, case)[turn['type'] - 1]
            expected = torch.tensor([objects.index(turn['update'][subject]) for subject in subjects])
            groups[len(subjects), len(objects)].append((*pair_inputs(text, hidden[text], subjects, objects), expected))
    batches = [tuple(map(torch.stack, zip(*rows, strict=True))) for rows in groups.values()]
    opt = torch.optim.AdamW(writer.parameters(), lr=.0004)
    rng = torch.Generator().manual_seed(SEED)
    trace = []
    for _ in range(16):
        losses = []
        for subjects, objects, positions, labels in batches:
            for idx in torch.randperm(len(labels), generator=rng).split(16):
                logits = writer(subjects[idx], objects[idx], positions[idx])
                loss = F.cross_entropy(logits.flatten(0, 1), labels[idx].flatten())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(float(loss.detach()))
        trace.append(sum(losses) / len(losses))
    return trace


def decode_value(vector, count, codebook, tokenizer):
    if vector is None:
        return None
    matched = (F.normalize(vector.view(count, -1), dim=-1) @ codebook.T).argmax(-1)
    return tokenizer.decode(matched.tolist())


def store_update(scene, turn, label, writer, hidden, table, codebook, tokenizer, keys, states, *, replace_current=False, span_policy=None, allow_partial=False):
    if label == 0:
        return {}
    subjects, values = atoms(turn['text'], scene)[label - 1]
    operands = pair_inputs(turn['text'], hidden, subjects, values)
    if span_policy is None:
        logits = writer(*(value.unsqueeze(0) for value in operands))[0]
    else:
        logits = span_policy(turn['text'], label, subjects, values, operands, hidden).clone()
    roster = scene['topics'] if label == 1 else scene['objects']
    positions = torch.tensor([roster.index(word) for word in subjects])
    bank = states[label - 1]
    if replace_current and bank is not None and len(values) > 1:
        current = bank.read(keys[label - 1][positions])
        for index, vector in enumerate(current):
            if float(vector.norm()) < .1:
                continue
            if label == 1:
                candidates = key_vectors(tokenizer, table, values)
                affinity, current_id = (candidates @ F.normalize(vector, dim=-1)).max(dim=0)
                observed = values[int(current_id)] if float(affinity) > .995 else None
            else:
                observed = decode_value(vector, 6, codebook, tokenizer)
            if observed in values:
                logits[index, values.index(observed)] = -torch.inf
    valid = torch.isfinite(logits).any(dim=-1)
    if not valid.any() or (not allow_partial and not valid.all()):
        return {}
    subjects = tuple(subject for subject, keep in zip(subjects, valid.tolist(), strict=True) if keep)
    positions = positions[valid]
    selected = [values[ix] for ix in logits[valid].argmax(-1).tolist()]
    if label == 1:
        targets = key_vectors(tokenizer, table, selected)
    else:
        ids = [tokenizer.encode(word, add_special_tokens=False) for word in selected]
        if any(len(words) != 6 for words in ids):
            raise ValueError('Each number must map to six token vectors')
        targets = codebook[torch.tensor(ids)].flatten(1)
    states[label - 1] = revise_associations(states[label - 1], keys[label - 1], targets, positions)
    return dict(zip(subjects, selected, strict=True))


def replay(cases, hidden, routes, writer, table, tokenizer, *, revisions=None, span_policy=None, allow_partial=False, inspect_banks=None):
    codebook = F.normalize(table, dim=-1)
    results, summary = [], Counter()
    position = 0
    for idx, scene in enumerate(cases):
        states = [None, None]
        keys = tuple(key_vectors(tokenizer, table, scene[key]) for key in ('topics','objects'))
        gold = [{}, {}]
        details = []
        for turn in scene['turns']:
            label = routes[position]
            replacement = revisions is not None and revisions[position]
            position += 1
            expected = turn['type']
            prev = tuple(states)
            actual = store_update(scene, turn, label, writer, hidden[turn['text']], table, codebook, tokenizer, keys, states,
                                  replace_current=replacement, span_policy=span_policy, allow_partial=allow_partial)
            if span_policy is not None and not actual:
                label = 0
            if expected:
                gold[expected - 1].update(turn['update'])
            want = [gold[1].get(gold[0].get(name)) for name in scene['topics']]
            got = [decode_value(chain_read(*states, subject)[1], 6, codebook, tokenizer) for subject in keys[0]]
            summary['turns'] += 1
            summary['intent'] += label == expected
            summary['write_turns'] += expected != 0
            summary['write_exact'] += expected != 0 and label == expected and actual == turn['update']
            summary['no_write_turns'] += expected == 0
            summary['no_write_exact'] += expected == 0 and all(a is b for a, b in zip(prev, states))
            summary['all_answers_exact'] += want == got
            summary['revision_turns'] += expected != 0 and len(turn['update']) == 1
            summary['revision_committed_exact'] += expected != 0 and len(turn['update']) == 1 and label == expected and actual == turn['update']
            detail = {'text': turn['text'], 'expected_action': expected, 'action': label, 'expected_write': turn['update'],
                      'written': actual, 'expected_answer': want, 'answer': got}
            if inspect_banks is not None:
                detail['banks'] = inspect_banks(scene, turn, keys, prev, states, gold, codebook)
            details.append(detail)
        summary['sessions'] += 1
        summary['final_state_exact'] += want == got
        results.append({'session': idx, 'turns': details})
    return {'summary': dict(summary), 'rows': results}


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    ref = args.binding / 'result.json'
    params = args.binding / 'binding.pt'
    files = (Path(__file__), Path('spora/research_relation_chain.py'), Path('spora/research_relation_updates.py'),
             Path('scripts/audit_spora_relation_chain.py'), args.checkpoint, ref, params, *(MODEL / name for name in FILES),
             *(args.layer22 / name for name in ('attention.pt','comparison.json')))
    sources = {path: digest(path) for path in files}
    if json.loads(ref.read_text(encoding='utf-8'))['weights_sha256'] != sources[params]:
        raise ValueError('Unverified relation binding artifact')
    saved = torch.load(params, weights_only=True, map_location='cpu')
    prior = {Path(path).resolve(): value for path, value in saved['sources'].items()}
    if any(prior.get(p.resolve()) != sources[p] for p in (args.checkpoint, args.layer22/'attention.pt',
                                                         *(MODEL / name for name in FILES))):
        raise ValueError('Relation binder was trained using different model sources')

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    model = runtime.decoder.eval().requires_grad_(False)
    if model.position_table_max_position < 2048:
        extend_positions(model, rotary, 2048)
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != saved['individual_sha256'] or saved['depth'] != 23:
        raise ValueError('Relation writer belongs to another frozen individual')
    layers = load_recurrent_replacements(model, (args.layer22,), sources[args.checkpoint])
    if tuple(layers) != (22,):
        raise ValueError('Expected only layer 22')
    groups = {key: list(scenes(key)) for key in PHRASES}
    entities = [{word for scene in cases for word in (*scene['topics'],*scene['objects'])} for cases in groups.values()]
    if any(a & b for i, a in enumerate(entities) for b in entities[i+1:]):
        raise ValueError('A held name overlaps another partition')
    if args.repair:
        groups['train'] = [enrich(case) for case in groups['train']]
    extractor = FrozenTurnFeatures(model, tokenizer, depth=23, single_sequence=True)
    with using(layers, 'recurrent'):
        cache = {split: evidence_features(extractor, cases) for split, cases in groups.items()}
    data = {split: route_features(cases, cache[split]) for split, cases in groups.items()}
    width = base.config.hidden_size
    writer = RelationBinding(width)
    writer.load_state_dict(saved['weights'], strict=True)
    writer.eval().requires_grad_(False)
    candidate = deepcopy(writer)
    writer_trace = fit_writer(candidate.requires_grad_(True), groups['train'], cache['train']) if args.repair else []
    candidate.eval().requires_grad_(False)
    gate = RelationTurnGate(width)
    trace = fit(gate, data['train'])
    gate.eval().requires_grad_(False)

    @torch.inference_mode()
    def routes(split, threshold):
        vector, admissible, _ = data[split]
        certainty, labels = gate(vector, admissible).softmax(-1).max(-1)
        return torch.where(certainty.ge(threshold), labels, 0).tolist()

    def rank(threshold):
        gold = data['calibration'][2].tolist()
        predicted = routes('calibration', threshold)
        correct = sum(a == b for a, b in zip(gold,predicted,strict=True))
        incorrect_writes = sum(p != 0 and p != y for y,p in zip(gold,predicted,strict=True))
        return correct - 2 * incorrect_writes, correct, threshold

    threshold = max((.4,.5,.6,.7,.8,.9,.95), key=rank)
    output = args.output / 'gate.pt'
    atomic_save({'weights': gate.state_dict(), 'candidate_writer': candidate.state_dict(),
                 'cutoff': threshold, 'individual_sha256': identity,
                 'sources': {str(path): value for path,value in sources.items()}}, output)
    table = base.get_input_embeddings().weight.detach()[:, ::24].float().cpu().contiguous()
    routing = routes('held', threshold)
    verified = torch.load(output, weights_only=True, map_location='cpu')
    gate.load_state_dict(verified['weights'], strict=True)
    candidate.load_state_dict(verified['candidate_writer'], strict=True)
    if routing != routes('held', threshold):
        raise ValueError('Reloaded gate changed the held routes')
    allowed = data['held'][1][:,1:]
    literal = torch.where(allowed.sum(-1) == 1, allowed.float().argmax(-1)+1, 0).tolist()
    with torch.inference_mode():
        given = data['held'][2].tolist()
        arms = {arm: replay(groups['held'], cache['held'], selected, binding, table, tokenizer)
                for arm, selected, binding in (
                    ('literal_type', literal, writer), ('learned', routing, writer), ('given_type', given, writer),
                    *((('updated_writer', routing, candidate), ('updated_writer_given_type', given, candidate))
                      if args.repair else ())
                )}
    if identity != frozen_digest(runtime.organism,runtime.state) or any(digest(path) != value for path,value in sources.items()):
        raise ValueError('An input or the original individual was modified')
    print({key: value['summary'] for key,value in arms.items()}, flush=True)
    store_json(args.output / 'result.json', {'arms': arms, 'threshold': threshold, 'development_rank': rank(threshold),
               'sizes': {name:len(group) for name,group in groups.items()}, 'training_loss': trace, 'writer_training_loss': writer_trace,
               'weights_sha256': digest(output), 'individual_sha256': identity,
               'sources': {str(path): value for path,value in sources.items()},
               'seconds': perf_counter() - started, 'peak_cuda_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','layer22','binding','output'):
        cli.add_argument(name,type=Path)
    cli.add_argument('--repair', action='store_true', help='Learn revision binding and paired no-write contrasts')
    main(cli.parse_args())
