"""Learn role-addressed writes from Chinese turns and replay both memory paths."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from torch.nn import functional as F

from scripts.audit_spora_dialogue_working_state import FrozenTurnFeatures
from scripts.audit_spora_role_working_state import (
    FILES, HELD, MODEL, SOURCE, AutoTokenizer, RoleWorkingState, atomic_save, compress_dimension, digest,
    encode_locations, extend_positions, frozen_digest, generate, grade, load_full_streamed, load_integrated_runtime,
    load_recurrent_replacements, make_head, read_persistent, read_versions, records, store_json, tokens, torch, using,
)
from scripts.train_spora_revision_slot_binding import TRAIN_SCENES
from spora.research_candidate_span_writer import CandidateSpanWriter, candidate_indices
from spora.research_dialogue_working_state import characters
from spora.research_role_working_state import ROLE_FEATURES, role_clauses, role_positions
from spora.research_role_transactions import complete_role_writes


FIELD = 'place'
SEED = 21906
WIDTH = 48
HELD_SCENES = (
    (('排练', '演出'), ('松影厅', '月芒馆', '石桥屋', '红槐台')),
    (('验收', '取货'), ('谷灯楼', '蓝角库', '落霞站', '听石门')),
    (('借阅', '还书'), ('槐子巷', '西雨亭', '青李苑', '海雾院')),
    (('集合', '拍照'), ('花洲坊', '浮香阁', '临溪堂', '秀菱门')),
)
CALIBRATION_SCENES = (
    (('合影', '报到'), ('东芊楼', '半舟阁', '乌沙门', '小池亭')),
    (('验票', '换装'), ('芙桥馆', '照水院', '平泉居', '南斗台')),
    (('入库', '装箱'), ('星门阁', '古渠院', '南柏亭', '云巷厅')),
)
FRESH_SCENES = (
    (('取样', '检修'), ('青垣亭', '水棠院', '石枝馆', '半桥厅')),
    (('点名', '领取物资'), ('蒲星门', '燕池阁', '晨谷屋', '蕉风廊')),
    (('走台', '布灯'), ('渡柳楼', '古松廊', '青原院', '西芦阁')),
    (('报幕', '合奏'), ('澄林台', '桑叶门', '麦湖馆', '云井房')),
)


def turn(kind, text, **changes):
    if any(text.count(value) != 1 for value in set(changes.values())):
        raise ValueError('Every target location needs one unambiguous span')
    return {'kind': kind, 'text': text, 'expected': changes}


def training_cases(*, scope=False):
    for index, (roles, (p, q, r), _) in enumerate(TRAIN_SCENES):
        a, b = roles
        for a, b in ((a, b), (b, a)):
            rows = (
                turn('initial', f'先记下这两件事，{a}在{p}，{b}在{q}。', **{a: p, b: q}),
                turn('initial', f'{b}去{q}，{a}安排到{p}，这就是最新安排。', **{b: q, a: p}),
                turn('single', f'把{a}从{p}挪到{r}，{b}照旧。', **{a: r}),
                turn('single', f'{b}不变，只将{a}改在{r}。', **{a: r}),
                turn('single', f'重新定了，{a}就在{r}进行。', **{a: r}),
                turn('both', f'两个地方都变了，改为在{r}{b}、在{q}{a}。', **{a: q, b: r}),
                turn('both', f'{a}和{b}都到{r}。', **{a: r, b: r}),
                turn('proposal', f'能考虑把{a}换到{r}吗？先别定。'),
                turn('proposal', f'我建议{b}去{r}，还没有定下来。'),
                turn('withdrawal', f'撤回刚才{a}改到{r}的想法，继续原安排。'),
                turn('withdrawal', f'{a}还是在{p}，不要改成{r}。'),
                turn('query', f'我确认一下，{a}和{b}分别在哪里？'),
                turn('query', f'有人问{a}是不是在{r}，你帮我查查。'),
                turn('topic', f'换个话题，{["怎么保存纸盒", "太阳从哪边升起", "怎样给盆栽浇水"][index % 3]}？'),
            )
            if scope:
                rows += (
                    turn('initial', f'{b}的地点是{q}；{a}这项，指定在{p}完成。', **{a: p, b: q}),
                    turn('initial', f'给{a}安排在{p}。{b}就放在{q}那头。', **{a: p, b: q}),
                    turn('single', f'从前在{p}做的{a}已经挪去{r}，{b}不用动。', **{a: r}),
                    turn('single', f'{b}照办；{a}有新场地，确定用{r}。', **{a: r}),
                    turn('both', f'确定两项都换：在{r}做{b}，在{q}做{a}。', **{a: q, b: r}),
                    turn('both', f'{a}的新场地改为{q}，{r}则改作{b}的地点。', **{a: q, b: r}),
                    turn('proposal', f'{a}是不是可以换到{r}？这只是个建议。'),
                    turn('ambiguous', f'等会改到{r}，原来那个地方先放着。'),
                )
            yield (a, b), rows


def held_cases(scenes):
    for index, (roles, (p, q, r, s)) in enumerate(scenes):
        for a, b in (roles, roles[::-1]):
            single = (f'原来在{p}的{a}现在确定改到{r}了；{b}原样。' if index % 2 == 0
                      else f'{b}沿用原安排，{a}这边场地已换成{r}。')
            yield (a, b), (
                turn('initial', f'地点先这样记：{b}定在{q}，至于{a}，放在{p}。', **{a: p, b: q}),
                turn('single', single, **{a: r}),
                turn('proposal', f'{b}要不改到{s}？我只是提个方案，还没确认。'),
                turn('withdrawal', f'刚提的{s}不用了，{b}的场地按原定的来。'),
                turn('query', f'{a}和{b}现在分别在哪儿？'),
                turn('topic', '说点别的，旧纸盒怎么防潮？'),
                turn('both', f'两项重新定：{r}现在给{b}，在{s}做{a}。', **{a: s, b: r}),
                turn('ambiguous', f'旧地方不用了，改去{p}吧。'),
            )


def fresh_cases():
    for index, (roles, (p, q, r, s)) in enumerate(FRESH_SCENES):
        for a, b in (roles, roles[::-1]):
            updates = (f'{a}的地点刚确认，改用{r}。{b}还按原地点办。',
                       f'有个正式调整：{b}沿用老安排；{r}作为{a}的新场地。')
            yield (a, b), (
                turn('initial', f'通知一下，{a}这项定在{p}，{b}那项的场地是{q}。', **{a: p, b: q}),
                turn('single', updates[index % 2], **{a: r}),
                turn('proposal', f'我在想要不要把{b}移到{s}，先不用记。'),
                turn('withdrawal', f'不要按我刚说的{s}办。{b}这个提议撤了。'),
                turn('query', f'把现在{a}和{b}的安排念一下。'),
                turn('topic', '另说一件事，楼下的窗户怎么擦？'),
                turn('both', f'场地都已重新确定。{b}这回在{r}；{a}则请到{s}。', **{a: s, b: r}),
                turn('ambiguous', f'地点还要挪一下，改成{p}好了。'),
            )


def examples(sequences):
    return [(row['text'], role, row['expected'].get(role), roles)
            for roles, turns in sequences for row in turns for role in roles]


def materialize(rows, extractor, *, restrict):
    texts = tuple(dict.fromkeys(text for text, *_ in rows))
    hidden = extractor(texts)
    width = hidden.shape[1]
    lookup = {text: i for i, text in enumerate(texts)}
    chars = characters([text for text, *_ in rows])
    roles = torch.stack([role_positions(text, role, width=width) for text, role, _, _ in rows])
    contexts = torch.cat((hidden[[lookup[text] for text, *_ in rows]].float(), roles), dim=-1)
    starts, ends = candidate_indices(width)
    coordinates = {(a, b): k + 1 for k, (a, b) in enumerate(zip(starts.tolist(), ends.tolist(), strict=True))}
    labels = []
    for text, _, value, _ in rows:
        start = text.index(value) if value else 0
        labels.append(coordinates[start, start + len(value) - 1] if value else 0)
    allowed = None
    if restrict:
        masks = torch.stack([role_clauses(text, registered, width=width)[role] for text, role, _, registered in rows])
        begin, end = masks[:, starts], masks[:, ends]
        allowed = (begin > 0) & (begin == end)
        if any(label and not bool(allowed[index, label - 1]) for index, label in enumerate(labels)):
            raise ValueError('A labelled span is outside its role clause')
    return chars, contexts, torch.tensor(labels), starts, ends, allowed


def span_logits(writer, chars, features, allowed, device):
    scores = writer(chars.to(device), features.to(device))[:, 0]
    if allowed is None:
        return scores
    return torch.cat((scores[:, :1], scores[:, 1:].masked_fill(~allowed.to(device), -torch.inf)), dim=1)


def fit(writer, materials, epochs, device):
    chars, features, labels, _, _, allowed = materials
    rng = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.AdamW(writer.parameters(), lr=.002)
    trace = []
    for epoch in range(epochs):
        losses = []
        for indices in torch.randperm(len(chars), generator=rng).split(16):
            target = labels[indices].to(device)
            mask = None if allowed is None else allowed[indices]
            logits = span_logits(writer, chars[indices], features[indices], mask, device)
            loss = (F.cross_entropy(logits, target, reduction='none') * (1 + .5 * target.ne(0))).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(writer.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        trace.append(sum(losses) / len(losses))
    return trace


@torch.inference_mode()
def candidates(writer, rows, materials, device):
    chars, features, _, starts, ends, allowed = materials
    logits = torch.cat([span_logits(writer, chars[i:i + 16], features[i:i + 16],
                                    None if allowed is None else allowed[i:i + 16], device).cpu()
                        for i in range(0, len(chars), 16)])
    best, index = logits[:, 1:].max(dim=1)
    return [(text[int(starts[i]):int(ends[i]) + 1], float(margin), expected)
            for (text, _, expected, _), i, margin in zip(rows, index, best - logits[:, 0], strict=True)]


def calibrate(scored):
    def rank(margin):
        predictions = [item if score >= margin else None for item, score, _ in scored]
        pairs = list(zip(predictions, (want for _, _, want in scored), strict=True))
        return (sum(pred == want for pred, want in pairs), -sum(pred is not None and want is None for pred, want in pairs),
                -abs(margin))

    return max((0., .5, 1., 2., 3., 4., 6., 8.), key=rank)


def replay(decoder, tokenizer, margin, held, predicted, reader_path, reader, role_order, settings, *, events=None,
           answer_kinds=('single', 'both'), shortlists=None, select_spans=None):
    model = decoder.base
    embedding = model.get_input_embeddings().weight.detach()
    columns = compress_dimension(embedding.shape[1]).to(model.device)
    codebook = F.normalize(embedding.index_select(1, columns).float(), dim=-1)
    accepted = {value for value, score, _ in predicted if score >= margin}
    if shortlists is not None:
        accepted.update(value for options in shortlists for value, score in options if score >= margin)
    valid = {value for value in accepted if 1 <= len(tokens(tokenizer, value)) <= 4
             and not set(tokens(tokenizer, value)) & set(tokenizer.all_special_ids)}
    basis = encode_locations(model, tokenizer, columns, settings, sorted(valid))
    decoded = read_versions({key: [(value.keys, value.values)] for key, value in basis.items()}, codebook)
    if any(tokenizer.decode(item[0].tolist()) != name for name, item in decoded.items()):
        raise ValueError('Recovered working memory differs from a committed span')
    value_by_tensor = {id(weight): tokenizer.decode(decoded[text][0].tolist()) for text, weight in basis.items()}
    pending = iter(predicted)
    alternatives = iter(shortlists) if shortlists is not None else None
    authorizations = iter(events) if events is not None else None
    summary, output = Counter(), []
    for roles, turns in held:
        state, gold, effects = RoleWorkingState(), {}, []
        for row in turns:
            proposals = {}
            proposed_options = {}
            for role in roles:
                value, score, expected = next(pending)
                if expected != row['expected'].get(role):
                    raise ValueError('Writer outputs detached from their labels')
                if score >= margin:
                    proposals[role] = value
                if alternatives is not None:
                    proposed_options[role] = next(alternatives)
            required = tuple(proposals) if authorizations is None else next(authorizations)
            prior = dict(state.entries)
            if select_spans is not None:
                proposals = {}
                for role in required:
                    previous = value_by_tensor[id(prior[role])] if role in prior else None
                    options = select_spans(proposed_options[role], row['text'], previous)
                    if options and options[0][1] >= margin:
                        proposals[role] = options[0][0]
            eligible = {role: value for role, value in proposals.items() if value in basis}
            changes = complete_role_writes(required, eligible)
            state = state.update({role: basis[value] for role, value in changes.items()})
            for role, weight in state.entries:
                if role in prior and role not in changes and prior[role] is not weight:
                    raise ValueError('Write changed an unrelated role tensor')
            gold |= row['expected']
            exact = changes == row['expected']
            state_exact = {role: value_by_tensor[id(weight)] for role, weight in state.entries} == gold
            summary[row['kind'] + '_total'] += 1
            summary[row['kind'] + '_exact'] += exact
            summary['false_edits'] += len(changes.keys() - row['expected'].keys())
            summary['event_exact'] += set(required) == set(row['expected'])
            summary['both_partial'] += row['kind'] == 'both' and len(changes) == 1
            summary['both_held'] += row['kind'] == 'both' and not changes
            summary['retired_selected'] += sum(row.get('retired', {}).get(role) == value for role, value in changes.items())
            summary['state_exact'] += state_exact
            effects.append({**row, 'predicted': proposals, 'required': required, 'applied': changes, 'exact': exact,
                            'state_exact': state_exact})
            if row['kind'] in answer_kinds:
                question = f'告诉接手的人{roles[0]}和{roles[1]}各在哪，写一句话。'
                available = dict(state.entries)
                if set(available) == set(roles):
                    answer = generate(model, tokenizer, reader, question, state, role_order, codebook, copy_role=True)
                    answer['eos'] = answer['token_ids'][-1:] == [tokenizer.eos_token_id]
                    stale = [value for earlier in effects[:-1] for value in earlier['expected'].values()
                             if value not in gold.values()]
                    all_places = {*gold.values(), *stale, *(v for e in effects for v in e['applied'].values())}
                    score = grade(answer, {'expected': gold, 'places': all_places, 'stale': '\x00'}, roles)
                    passed = score['passed'] and not any(value in answer['answer'] for value in stale)
                    effects[-1]['answer'] = {**answer, 'passed': passed}
                else:
                    passed = False
                    effects[-1]['answer'] = {'passed': False, 'missing_roles': sorted(set(roles) - available.keys())}
                summary['answer_' + row['kind'] + '_correct'] += passed
        summary['chain_complete'] += all(row['exact'] and row['state_exact'] and row.get('answer', {}).get('passed', True)
                                         for row in effects)
        output.append({'roles': roles, 'turns': effects})
    return {'summary': dict(summary), 'rows': output, 'margin': margin, 'reader_sha256': digest(reader_path)}


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    writer_settings = SOURCE / 'adapters.pt'
    root = Path(__file__).resolve().parents[1]
    sources = {str(path): digest(path) for path in (Path(__file__), root / 'spora/research_candidate_span_writer.py',
        root / 'spora/research_role_working_state.py', args.checkpoint, args.reference / 'result.json',
        args.reference / 'head.pt', writer_settings, *(MODEL / name for name in FILES),
        args.layer22 / 'attention.pt', args.layer22 / 'comparison.json')}
    reference = json.loads((args.reference / 'result.json').read_text(encoding='utf-8'))
    reader_path = args.reference / 'head.pt'
    if not reference['copy_role'] or reference['head_sha256'] != sources[str(reader_path)]:
        raise ValueError('Expected the verified role-and-location reader')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(stage_output_projection=True)
    rotary = model.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, model, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < 2048:
        extend_positions(decoder, rotary, 2048)
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != reference['individual_sha256']:
        raise ValueError('The reader was tested on a different individual')
    layer = load_recurrent_replacements(decoder, (args.layer22,), sources[str(args.checkpoint)])
    if tuple(layer) != (22,):
        raise ValueError('Expected layer 22')
    train, calibration = list(training_cases(scope=args.clause_scope)), list(held_cases(CALIBRATION_SCENES))
    previous = list(held_cases(HELD_SCENES))
    held = list(fresh_cases()) if args.clause_scope else previous
    partitions = [{role for roles, _ in seq for role in roles} for seq in (train, calibration, held)]
    if any(a & b for i, a in enumerate(partitions) for b in partitions[i + 1:]):
        raise ValueError('Training, calibration and held action names must be distinct')
    extractor = FrozenTurnFeatures(decoder, tokenizer)
    train_rows, calibration_rows, held_rows = map(examples, (train, calibration, held))
    device = model.device
    writer = CandidateSpanWriter(WIDTH, feature_width=model.config.hidden_size + ROLE_FEATURES, fields=(FIELD,)).to(device)
    trace = fit(writer, materialize(train_rows, extractor, restrict=args.clause_scope), args.epochs, device)
    writer.eval().requires_grad_(False)
    calibration_scores = candidates(writer, calibration_rows, materialize(calibration_rows, extractor, restrict=args.clause_scope), device)
    margin = calibrate(calibration_scores)
    weights = args.output / 'writer.pt'
    atomic_save({'weights': writer.state_dict(), 'margin': margin, 'width': WIDTH, 'sources': sources,
                 'clause_scope': args.clause_scope}, weights)
    reloaded = CandidateSpanWriter(WIDTH, feature_width=model.config.hidden_size + ROLE_FEATURES, fields=(FIELD,)).to(device)
    reloaded.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu')['weights'], strict=True)
    reloaded.eval().requires_grad_(False)
    predicted = candidates(reloaded, held_rows, materialize(held_rows, extractor, restrict=args.clause_scope), device)
    role_order = tuple(sorted(partitions[2] | {role for roles, _ in previous for role in roles}))
    saved = torch.load(reader_path, map_location='cpu', weights_only=True)['weights']
    reader = make_head(model, tokenizer, saved['scaffold_tokens'], role_order)
    reader.load_state_dict(saved, strict=True)
    reader.to(device).eval().requires_grad_(False)
    settings = torch.load(writer_settings, weights_only=True, map_location='cpu')
    torch.cuda.empty_cache()
    model.lm_head.to(device)
    with using(layer, 'recurrent'), torch.inference_mode():
        memory = records(runtime.organism, HELD)
        prior = read_persistent(decoder, tokenizer, runtime.organism, memory)
        report = replay(decoder, tokenizer, margin, held, predicted, reader_path, reader, role_order, settings)
        if args.clause_scope:
            prev_rows = examples(previous)
            prev_predictions = candidates(reloaded, prev_rows, materialize(prev_rows, extractor, restrict=True), device)
            report['previous'] = replay(decoder, tokenizer, margin, previous, prev_predictions, reader_path,
                                         reader, role_order, settings)
        later = read_persistent(decoder, tokenizer, runtime.organism, memory)
    if (identity != frozen_digest(runtime.organism, runtime.state)
            or any(digest(Path(name)) != value for name, value in sources.items())):
        raise ValueError('Training changed an input or the existing individual')
    store_json(args.output / 'result.json', {**report, 'trace': trace, 'evaluation_counts': [len(calibration_rows), len(held_rows)],
               'training_rows': len(train_rows), 'clause_scope': args.clause_scope,
               'persistent': later, 'persistent_unchanged': prior == later,
               'writer_sha256': digest(weights), 'sources': sources, 'individual_sha256': identity,
               'seconds': perf_counter() - started, 'peak_cuda_bytes': torch.cuda.max_memory_allocated()})
    print(report['summary'], 'margin', margin, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'layer22', 'reference', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--clause-scope', action='store_true', help='Restrict candidate locations to their role clauses')
    main(parser.parse_args())
