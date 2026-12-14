"""Evaluate old/new span rankings and complete writes for one or both roles."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from torch.nn import functional as F

from scripts.audit_spora_role_state_writer import (
    CALIBRATION_SCENES, FIELD, FILES, HELD, MODEL, ROLE_FEATURES, SEED, SOURCE, TRAIN_SCENES, WIDTH,
    AutoTokenizer, CandidateSpanWriter, FrozenTurnFeatures, atomic_save, calibrate, candidates, digest, examples,
    extend_positions, frozen_digest, held_cases, load_full_streamed, load_integrated_runtime,
    load_recurrent_replacements, make_head, materialize, read_persistent, records, replay, span_logits, store_json,
    torch, training_cases, turn, using,
)
from spora.research_role_transactions import RoleUpdateIntent, complete_role_writes
from spora.research_role_working_state import role_clauses


EXTRA_SITES = ('平河湾', '榆林舍', '风松园', '白灯厅', '荷北屋', '夏泉阁',
               '角杉亭', '秀石院', '樱谷台', '蒲木站', '岩湾巷', '雨草房')
HARD_SCENES = (
    (('补录', '装台'), ('白莲馆', '高槐院', '竹园屋', '石河阁')),
    (('抄表', '归档'), ('花岭居', '北辰门', '青湖台', '水泉厂')),
    (('量尺', '贴签'), ('海芦房', '涧南亭', '山兰路', '东沙居')),
    (('检票', '收布'), ('秋台阁', '燕草室', '松湾门', '古香厅')),
)
FRESH_SCENES = (
    (('备餐', '分发'), ('芝河屋', '连芦亭', '心雨阁', '晨松台')),
    (('归箱', '校验'), ('霞塘门', '绿园楼', '阳湾阁', '厚谷院')),
    (('登记物品', '发放钥匙'), ('榆石镇', '高桂院', '半铃门', '西云坊')),
    (('巡场', '收材料'), ('松洛池', '露潭阁', '竹阳站', '望津馆')),
)
LIFECYCLE_SCENES = (
    (('开封', '打包'), ('柳青居', '榆雨楼', '荔明台', '青木馆')),
    (('检查灯光', '发行手册'), ('风禾厅', '紫渠苑', '赤鹿巷', '木云庭')),
    (('配菜', '收盘'), ('景石门', '桂明台', '乌竹院', '寒水巷')),
    (('试听', '复核音量'), ('乔桥庭', '碧林楼', '海风馆', '芦亭坊')),
    (('画线', '摆桌'), ('银桦厅', '千灯阁', '斜竹库', '洄水台')),
    (('拆架', '封箱'), ('朱枝亭', '清麦道', '荷树园', '宁叶场')),
)


def transition(kind, text, changes, retired):
    if any(value not in text for value in retired.values()):
        raise ValueError('A contrast needs to expose the retired place in the turn')
    return {**turn(kind, text, **changes), 'retired': retired}


def supervision():
    yield from training_cases(scope=True)
    for (roles, (p, q, r), _), s in zip(TRAIN_SCENES, EXTRA_SITES, strict=True):
        for a, b in (roles, roles[::-1]):
            for old, new in ((p, r), (r, p)):
                yield (a, b), (
                    transition('single', f'原在{old}的{a}改在{new}。{b}照常。', {a: new}, {a: old}),
                    transition('single', f'{a}以{new}为准；原定{a}的{old}作废。', {a: new}, {a: old}),
                    transition('single', f'确定{a}换地方：{old}不用，改到{new}，{b}原样。', {a: new}, {a: old}),
                    transition('both', f'两处都要换，{a}从{old}到{new}；{b}从{q}到{s}。',
                               {a: new, b: s}, {a: old, b: q}),
                    transition('both', f'{s}给{b}，旧址{q}停用；{new}给{a}，{old}废弃。',
                               {a: new, b: s}, {a: old, b: q}),
                    turn('proposal', f'先讨论，不要改。能不能让{a}从{old}挪到{new}，{b}从{q}调到{s}？'),
                )


def retention_examples():
    for (roles, (p, q, r), _), s in zip(TRAIN_SCENES, EXTRA_SITES, strict=True):
        for a, b in (roles, roles[::-1]):
            yield (a, b), (
                turn('single', f'{b}还是原样；{a}这边已排到{r}，旧点{p}不用了。', **{a: r}),
                turn('single', f'把在{p}做的{a}移到{r}。至于{b}，继续按老计划。', **{a: r}),
                turn('single', f'{a}确定现用{r}，从前的{p}撤下；{b}这项不用跟着动。', **{a: r}),
                turn('single', f'{b}的{q}仍然有效，只调整{a}到{r}。', **{a: r}),
                turn('single', f'{b}的地点不需要另定，保持已登记的地点。{r}给{a}用。', **{a: r}),
                turn('single', f'{a}的新址是{r}；{b}保留{q}，不属于这次调整。', **{a: r}),
                turn('both', f'确认两个动作的地址都换，{s}用于{b}，{r}用于{a}。', **{a: r, b: s}),
                turn('both', f'不沿用其中任何一个原址：{a}从{p}移到{r}，{b}由{q}转到{s}。', **{a: r, b: s}),
                turn('withdrawal', f'刚说{a}可换到{r}只是设想，收回这个设想。{b}也按原来办。'),
            )


def lifecycle_examples():
    for (roles, (p, q, r), _), s in zip(TRAIN_SCENES, EXTRA_SITES, strict=True):
        for a, b in (roles, roles[::-1]):
            yield (a, b), (
                turn('initial', f'现定两项，{a}在{p}办，{b}在{q}办。', **{a: p, b: q}),
                turn('initial', f'需要登记的安排：{a}这项在{p}进行；去{q}完成{b}。', **{a: p, b: q}),
                turn('initial', f'到{p}处理{a}，到{q}办理{b}，两个地点都已经定下来了。', **{a: p, b: q}),
                turn('initial', f'{b}去{q}那边做。{a}就在{p}开展。', **{a: p, b: q}),
                turn('proposal', f'提过把{b}改去{s}，我们只是在商量。'),
                turn('withdrawal', f'把{b}改到{s}这个提议取消，{b}的地点还是{q}。'),
                turn('withdrawal', f'{a}去{r}的建议作废；{a}按原先{p}不动。'),
                turn('withdrawal', f'{a}改去{r}的想法撤了，继续原安排。'),
                turn('withdrawal', f'说过要在{s}做{b}，但只是提案，收回这条。'),
                transition('single', f'把{b}改到{s}这个提议已经确认，{q}取消。', {b: s}, {b: q}),
                transition('single', f'{a}的旧地点{p}作废，确认去{r}开展{a}。', {a: r}, {a: p}),
                transition('both', f'确定{a}在{r}办（原来是{p}），{b}在{s}办（原来是{q}）。',
                           {a: r, b: s}, {a: p, b: q}),
            )


def holdout():
    for index, (roles, (x, q, y, s)) in enumerate(HARD_SCENES):
        for a, b, p, r in ((*roles, x, y), (*roles[::-1], y, x)):
            proposed = f'{b}是不是能从{q}换到{s}？我还在考虑，别写进去。'
            single = (f'从前在{p}办的{a}现已定在{r}，{b}的位置如常。' if index % 2 == 0
                      else f'{b}的安排不用调整；{a}在{r}开展，之前的{p}取消。')
            both = (f'两项均已重定：原在{r}的{a}去{s}，原在{q}的{b}去{p}。' if index % 2 == 0
                    else f'请用这两条确认结果：{s}用作{a}的新地点（旧址{r}），{p}用作{b}的新地点（旧址{q}）。')
            yield (a, b), (
                turn('initial', f'先登记，{b}这项放到{q}，{a}那项放到{p}。', **{a: p, b: q}),
                transition('single', single, {a: r}, {a: p}),
                turn('proposal', proposed),
                turn('withdrawal', f'刚聊的{s}不用了，{b}按原安排。'),
                turn('query', f'帮我核对，目前{a}和{b}各用哪个地方？'),
                turn('topic', '另问一件事，胶带怎么收纳？'),
                transition('both', both, {a: s, b: p}, {a: r, b: q}),
                turn('ambiguous', f'地点有变化，换到{q}吧。'),
            )


def fresh_holdout():
    for index, (roles, (x, q, y, s)) in enumerate(FRESH_SCENES):
        for a, b, p, r in ((*roles, x, y), (*roles[::-1], y, x)):
            single = (f'{b}这次不涉及场地变更，{a}原来的{p}要换掉，新地点是{r}。' if index % 2
                      else f'{a}现定在{r}，{p}作废。留给{b}的原地点继续使用。')
            both = (f'两处的新安排都落定了：{a}在{s}开展，原来的{r}停用；{b}改到{p}，{q}取消。'
                    if index % 2 else f'更新两个活动的地址。{a}由{r}改为{s}，{b}由{q}改为{p}。')
            yield (a, b), (
                turn('initial', f'现有安排如下，{a}在{p}办，{b}在{q}办。', **{a: p, b: q}),
                transition('single', single, {a: r}, {a: p}),
                turn('proposal', f'曾考虑把{b}从{q}挪到{s}，还得商量。'),
                turn('withdrawal', f'{b}去{s}这个提议作罢，按原地点继续。'),
                turn('query', f'请复述{a}和{b}最新确认的场地。'),
                turn('topic', '换个话题，厨房窗台怎么清洁？'),
                transition('both', both, {a: s, b: p}, {a: r, b: q}),
                turn('ambiguous', f'决定用{q}做新的地点。'),
            )


def lifecycle_holdout():
    for index, (roles, (x, q, y, s)) in enumerate(LIFECYCLE_SCENES):
        for a, b, p, r in ((*roles, x, y), (*roles[::-1], y, x)):
            openings = (f'请记一下，{a}在{p}操办，{b}放在{q}处理。',
                        f'把下面两处存起来：到{q}做{b}，腾出{p}作为{a}的场地。',
                        f'{b}的工作就在{q}落地；{a}一项选在{p}实施。')
            retractions = (f'更改{b}去{s}这条提案不成立，原先的{q}保留。',
                           f'收回刚才的方案，{b}还是在{q}，那个{s}不要登记。',
                           f'{s}只是{b}的备选，已经否决，把它从提议里删掉。')
            changes = (f'{a}原本在{p}办，现在敲定用{r}，{b}继续照原计划。',
                       f'{r}改作{a}的新地点，旧址{p}停用。{b}仍用原来的{q}。')
            batch = (f'这次两个动作都调地点：{a}在{s}进行，原来{r}撤掉；{b}现用{p}，以前的{q}作废。'
                     if index % 2 else f'现在都已确认，{b}从{q}调整至{p}，{a}从{r}调整至{s}。')
            yield (a, b), (
                turn('initial', openings[index % len(openings)], **{a: p, b: q}),
                transition('single', changes[index % 2], {a: r}, {a: p}),
                turn('proposal', f'我们能否让{b}换到{s}？我只是在提议。'),
                turn('withdrawal', retractions[index % len(retractions)]),
                turn('query', f'{a}和{b}目前确定的场地分别是哪两个？'),
                turn('topic', '暂时聊点别的，木柜潮了如何处理？'),
                transition('both', batch, {a: s, b: p}, {a: r, b: q}),
                turn('ambiguous', f'最后改去{q}，至于是哪项等我想好了再说。'),
            )


def rivals(sequences, materials):
    _, _, targets, starts, ends, allowed = materials
    index = {(a, b): i + 1 for i, (a, b) in enumerate(zip(starts.tolist(), ends.tolist(), strict=True))}
    negatives = []
    for roles, turns in sequences:
        for row in turns:
            for role in roles:
                old = row.get('retired', {}).get(role)
                j = 0
                if old and row['text'].count(old) == 1:
                    start = row['text'].index(old)
                    j = index[start, start + len(old) - 1]
                    if not allowed[len(negatives), j - 1] or targets[len(negatives)] == j:
                        j = 0
                negatives.append(j)
    return torch.tensor(negatives)


def boundary_rivals(data):
    _, _, expected, starts, ends, allowed = data
    coordinates = list(zip(starts.tolist(), ends.tolist(), strict=True))
    index = {bounds: i + 1 for i, bounds in enumerate(coordinates)}
    rivals = torch.zeros(len(expected), 4, dtype=torch.long)
    for i, target in enumerate(expected.tolist()):
        if target == 0:
            continue
        start, end = coordinates[target - 1]
        for j, bounds in enumerate(((start - 1, end), (start, end + 1), (start + 1, end), (start, end - 1))):
            candidate = index.get(bounds, 0)
            if candidate and allowed[i, candidate - 1]:
                rivals[i, j] = candidate
    return rivals


def fit_spans(writer, data, retired, epochs, device, *, boundaries=None, conditioned=False):
    chars, features, labels, _, _, allowed = data
    rng = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.AdamW(writer.parameters(), lr=.0006)
    trace = []
    training = labels.ne(0).nonzero().flatten() if conditioned else torch.arange(len(chars))
    for epoch in range(epochs):
        losses = []
        for ids in training[torch.randperm(len(training), generator=rng)].split(24):
            targets, negatives = labels[ids].to(device), retired[ids].to(device)
            logits = span_logits(writer, chars[ids], features[ids], allowed[ids], device)
            if conditioned:
                loss = F.cross_entropy(logits[:, 1:], targets - 1)
            else:
                loss = (F.cross_entropy(logits, targets, reduction='none') * (1 + .5 * targets.ne(0))).mean()
            mask = negatives.ne(0)
            if mask.any():
                indices = torch.arange(len(ids), device=device)[mask]
                new_scores = logits[indices, targets[mask]]
                old_scores = logits[indices, negatives[mask]]
                loss = loss + .5 * F.softplus(1. - new_scores + old_scores).mean()
            if boundaries is not None:
                neighboring = boundaries[ids].to(device)
                compared = neighboring.ne(0)
                if compared.any():
                    positive = logits.gather(1, targets[:, None]).expand_as(neighboring)
                    nearby = logits.gather(1, neighboring)
                    loss = loss + .3 * F.softplus(1. - positive[compared] + nearby[compared]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(writer.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        trace.append(sum(losses) / len(losses))
        print('span epoch', epoch + 1, trace[-1], flush=True)
    return trace


def intent_data(sequences, materials):
    chars, features, _, _, _, _ = materials
    hidden = F.layer_norm(features[::2, :, :-ROLE_FEATURES], (features.shape[-1] - ROLE_FEATURES,))
    length = chars[::2].ne(0).sum(dim=1)
    valid = chars[::2].ne(0)
    mean = (hidden * valid[..., None]).sum(dim=1) / length[:, None]
    last = hidden[torch.arange(len(length)), length - 1]
    owners, labels, masks = [], [], []
    for roles, turns in sequences:
        for row in turns:
            owners.append(roles)
            active = role_clauses(row['text'], roles, width=chars.shape[1])
            masks.append(torch.stack([active[role].ne(0) for role in roles]))
            labels.append(sum(1 << i for i, role in enumerate(roles) if role in row['expected']))
    scope = torch.stack(masks)
    width = scope.sum(dim=-1)
    pooled = (scope.float() @ hidden) / width.clamp_min(1)[..., None]
    return (torch.cat((mean, last), dim=-1), pooled, width.ne(0)), torch.tensor(labels), owners


def fit_intent(module, data, epochs):
    inputs, labels, _ = data
    optimizer = torch.optim.AdamW(module.parameters(), lr=.002)
    rng = torch.Generator().manual_seed(SEED)
    losses = []
    for _ in range(epochs):
        for ids in torch.randperm(len(labels), generator=rng).split(48):
            loss = F.cross_entropy(module(*(x[ids] for x in inputs)), labels[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        losses.append(float(loss.detach()))
    return losses


@torch.inference_mode()
def decisions(module, data):
    inputs, labels, owners = data
    choices = module(*inputs).argmax(dim=-1).tolist()
    return [tuple(role for i, role in enumerate(pair) if value & (1 << i))
            for pair, value in zip(owners, choices, strict=True)], sum(a == b for a, b in zip(choices, labels.tolist(), strict=True))


def check_incomplete(report):
    result = Counter()
    for row in report['rows']:
        for turn_info in row['turns']:
            required = turn_info['required']
            if turn_info['kind'] != 'both' or set(required) != turn_info['expected'].keys():
                continue
            for missing in required:
                full = turn_info['expected']
                without = {role: value for role, value in full.items() if role != missing}
                result['total'] += 1
                result['withheld'] += not complete_role_writes(required, without)
    return dict(result)


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    root = Path(__file__).resolve().parents[1]
    paths = (Path(__file__), root / 'scripts/audit_spora_role_state_writer.py',
             root / 'spora/research_role_transactions.py', root / 'spora/research_role_working_state.py',
             args.checkpoint, args.layer22 / 'attention.pt', args.layer22 / 'comparison.json',
             args.reader / 'head.pt', args.reader / 'result.json', args.writer / 'writer.pt',
             args.writer / 'result.json', SOURCE / 'adapters.pt', *(MODEL / name for name in FILES))
    prior_dir = args.lifecycle_reference or args.event_reference
    if prior_dir is not None:
        paths += (prior_dir / 'role-transaction.pt', prior_dir / 'result.json')
    sources = {str(path): digest(path) for path in paths}
    reader_report = json.loads((args.reader / 'result.json').read_text(encoding='utf-8'))
    writer_report = json.loads((args.writer / 'result.json').read_text(encoding='utf-8'))
    if (not reader_report['copy_role'] or not writer_report['clause_scope']
            or reader_report['head_sha256'] != sources[str(args.reader / 'head.pt')]
            or writer_report['writer_sha256'] != sources[str(args.writer / 'writer.pt')]):
        raise ValueError('Expected the established joint reader and scoped writer')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(stage_output_projection=True)
    rotary = model.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, model, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < 2048:
        extend_positions(decoder, rotary, 2048)
    identity = frozen_digest(runtime.organism, runtime.state)
    if any(old['individual_sha256'] != identity for old in (reader_report, writer_report)):
        raise ValueError('A reference used a different individual')
    layer = load_recurrent_replacements(decoder, (args.layer22,), sources[str(args.checkpoint)])
    if tuple(layer) != (22,):
        raise ValueError('Expected the established single-layer candidate')
    refined = prior_dir is not None
    lifecycle = args.lifecycle_reference is not None
    train = list(supervision()) + (list(retention_examples()) if refined else [])
    if lifecycle:
        train += list(lifecycle_examples())
    calibrating = list(held_cases(CALIBRATION_SCENES))
    held = list(lifecycle_holdout() if lifecycle else fresh_holdout() if refined else holdout())
    separate = [{role for roles, _ in group for role in roles} for group in (train, calibrating, held)]
    if any(a & b for i, a in enumerate(separate) for b in separate[i + 1:]):
        raise ValueError('Evaluation must use unseen roles')
    extractor = FrozenTurnFeatures(decoder, tokenizer)
    train_rows, cal_rows, held_rows = map(examples, (train, calibrating, held))
    train_features, cal_features, held_features = [materialize(rows, extractor, restrict=True)
                                                   for rows in (train_rows, cal_rows, held_rows)]
    before = torch.load(args.writer / 'writer.pt', map_location='cpu', weights_only=True)
    device = model.device
    writer = CandidateSpanWriter(WIDTH, feature_width=model.config.hidden_size + ROLE_FEATURES, fields=(FIELD,)).to(device)
    intent = RoleUpdateIntent(model.config.hidden_size)
    old_events = None
    development = None
    replay_development = None
    contrast_spans = 0
    boundary_spans = 0
    if refined:
        prior_path = prior_dir / 'role-transaction.pt'
        prior_result = json.loads((prior_dir / 'result.json').read_text(encoding='utf-8'))
        if (prior_result['candidate_sha256'] != sources[str(prior_path)]
                or prior_result['individual_sha256'] != identity):
            raise ValueError('The event reference differs from the frozen span candidate')
        prior_candidate = torch.load(prior_path, weights_only=True, map_location='cpu')
        writer.load_state_dict(prior_candidate['writer'], strict=True)
        intent.load_state_dict(prior_candidate['intent'], strict=True)
        old_events, _ = decisions(intent.eval(), intent_data(held, held_features))
        earlier = list(fresh_holdout() if lifecycle else holdout())
        earlier_rows = examples(earlier)
        earlier_features = materialize(earlier_rows, extractor, restrict=True)
        development = intent_data(earlier, earlier_features)
        _, old_development = decisions(intent, development)
        margin = prior_candidate['margin']
        trace = []
    else:
        writer.load_state_dict(before['weights'], strict=True)
        old = candidates(writer.eval(), held_rows, held_features, device)
        neg = rivals(train, train_features)
        contrast_spans = int(neg.count_nonzero())
        trace = fit_spans(writer.train(), train_features, neg, args.epochs, device)
        margin = calibrate(candidates(writer.eval(), cal_rows, cal_features, device))
    if lifecycle:
        old = candidates(writer.eval(), held_rows, held_features, device)
        old_margin = margin
        neg = rivals(train, train_features)
        neighbors = boundary_rivals(train_features)
        contrast_spans = int(neg.count_nonzero())
        boundary_spans = int(neighbors.count_nonzero())
        trace = fit_spans(writer.train(), train_features, neg, args.epochs, device, boundaries=neighbors)
        margin = calibrate(candidates(writer.eval(), cal_rows, cal_features, device))
    writer.eval().requires_grad_(False)
    intent_trace = fit_intent(intent.train(), intent_data(train, train_features), 16)
    weights = args.output / 'role-transaction.pt'
    atomic_save({'writer': writer.state_dict(), 'intent': intent.state_dict(), 'margin': margin,
                 'sources': sources, 'individual_sha256': identity}, weights)
    saved = torch.load(weights, weights_only=True, map_location='cpu')
    writer.load_state_dict(saved['writer'], strict=True)
    intent.load_state_dict(saved['intent'], strict=True)
    after = candidates(writer, held_rows, held_features, device)
    events, intent_correct = decisions(intent.eval(), intent_data(held, held_features))
    dev_control = None if development is None else {
        'before': old_development, 'after': decisions(intent, development)[1], 'count': len(development[1])}
    role_order = set(separate[2])
    if lifecycle:
        replay_development = (earlier, candidates(writer, earlier_rows, earlier_features, device), decisions(intent, development)[0])
        role_order.update(role for roles, _ in earlier for role in roles)
    del train_features, cal_features, held_features
    reader_path = args.reader / 'head.pt'
    role_order = tuple(sorted(role_order))
    read_weights = torch.load(reader_path, weights_only=True, map_location='cpu')['weights']
    reader = make_head(model, tokenizer, read_weights['scaffold_tokens'], role_order)
    reader.load_state_dict(read_weights, strict=True)
    reader.to(device).eval().requires_grad_(False)
    settings = torch.load(SOURCE / 'adapters.pt', weights_only=True, map_location='cpu')
    torch.cuda.empty_cache()
    model.lm_head.to(device)
    reports = {}
    with using(layer, 'recurrent'), torch.inference_mode():
        memory = records(runtime.organism, HELD)
        prior = read_persistent(decoder, tokenizer, runtime.organism, memory)
        if lifecycle:
            controls = (('previous_pipeline', old, old_margin, old_events), ('updated_spans', after, margin, old_events))
        else:
            first = (('previous_intent', after, margin, old_events),) if refined else (('baseline', old, before['margin'], None),)
            controls = (*first, ('contrast', after, margin, None))
        answer_kinds = ('single', 'query', 'both') if lifecycle else ('single', 'both')
        for name, predicted, cutoff, approval in (*controls, ('transaction', after, margin, events)):
            reports[name] = replay(decoder, tokenizer, cutoff, held, predicted, reader_path, reader, role_order,
                                   settings, events=approval, answer_kinds=answer_kinds)
            print(name, reports[name]['summary'], flush=True)
        earlier_report = None
        if replay_development is not None:
            earlier, previous_predictions, previous_events = replay_development
            earlier_report = replay(decoder, tokenizer, margin, earlier, previous_predictions, reader_path,
                                    reader, role_order, settings, events=previous_events, answer_kinds=answer_kinds)
            print('development replay', earlier_report['summary'], flush=True)
        later = read_persistent(decoder, tokenizer, runtime.organism, memory)
    if (identity != frozen_digest(runtime.organism, runtime.state)
            or any(digest(Path(name)) != value for name, value in sources.items())):
        raise ValueError('Training changed a protected input or the existing individual')
    store_json(args.output / 'result.json', {'arms': reports, 'development_replay': earlier_report, 'intent_correct': intent_correct,
               'development_intent': dev_control,
               'dropped_span_checks': check_incomplete(reports['transaction']), 'candidate_sha256': digest(weights),
               'training_rows': len(train_rows), 'contrast_spans': contrast_spans, 'boundary_spans': boundary_spans, 'span_loss': trace,
               'intent_loss': intent_trace, 'persistent_unchanged': prior == later, 'persistent': later,
               'sources': sources, 'individual_sha256': identity, 'seconds': perf_counter() - started,
               'peak_cuda_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'layer22', 'reader', 'writer', 'output'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--epochs', type=int, default=5)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument('--event-reference', type=Path, help='Freeze a matched span writer and refine event intentions')
    modes.add_argument('--lifecycle-reference', type=Path, help='Improve registration, updates and withdrawals together')
    main(cli.parse_args())
