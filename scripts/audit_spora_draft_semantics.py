"""Compare grounded Chinese draft actions with and without session-state inputs."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from torch.nn import functional as F

from scripts.audit_spora_role_state_writer import (
    FILES, MODEL, SEED, AutoTokenizer, FrozenTurnFeatures, atomic_save, digest, extend_positions, frozen_digest,
    load_full_streamed, load_integrated_runtime, load_recurrent_replacements, store_json, torch, using,
)
from spora.research_candidate_span_writer import CandidateSpanWriter, candidate_indices
from spora.research_dialogue_working_state import characters
from spora.research_draft_semantics import ACTIONS, TARGETED, DraftSemanticActions
from spora.research_role_draft_language import parse_draft_instruction


TRAIN = (
    (('版面调整', '校对'), '青云楼'), (('查灯', '挂布'), '榕河亭'), (('打样', '验色'), '白塘馆'),
    (('拆箱', '装袋'), '榆枝厅'), (('摇铃', '报幕'), '蓝杏院'), (('取件', '覆膜'), '清羽台'),
    (('问询', '办理'), '南草坊'), (('搬桌', '收椅'), '淡竹门'), (('试读', '录音'), '老桂屋'),
    (('制作封面', '印刷小样'), '湖明廊'), (('捡球', '记分'), '花港巷'), (('换水', '称料'), '荷泉场'),
)
CALIBRATION = ((('换票', '领物'), '杨柳台'), (('排稿', '打印'), '枫南楼'), (('订花', '取伞'), '白鹭院'))
HELD = (
    (('排练', '演出'), '石泉坊'), (('收材料', '整理资料'), '雨桥站'),
    (('登台', '试音'), '桂亭院'), (('捆扎', '登记箱号'), '槐桥厅'),
    (('看场地', '摆设备'), '蓝雨阁'), (('签收', '归档'), '蕉石馆'),
)


def row(text, roles, missing, focus, action='none', target=None, place=None):
    return {'text': text, 'roles': roles, 'missing': tuple(missing), 'focus': focus,
            'action': action, 'target': target, 'place': place}


def train_rows():
    for (a, b), place in TRAIN:
        for roles in ((a, b), (b, a)):
            a, b = roles
            for proposal in (f'{a}的地点选在{place}。', f'把{a}安排到{place}这边。', f'{a}就写在{place}。'):
                yield row(proposal, roles, roles, None, 'stage', a, place)
            for text in (f'还空着的那一项放到{place}。', f'剩下的地点填{place}就行。', f'另一件没写的事用{place}。'):
                yield row(text, roles, (a,), b, 'stage', a, place)
                yield row(text, roles, (b,), a, 'stage', b, place)
                yield row(text, roles, roles, None)
            for text in (f'刚才说的那件事改在{place}。', f'它先记到{place}。'):
                yield row(text, roles, (), a, 'stage', a, place)
                yield row(text, roles, (), b, 'stage', b, place)
                yield row(text, roles, (), None)
            for text, target in ((f'前面那个动作写{place}。', a), (f'排在第二的先记到{place}。', b)):
                yield row(text, roles, roles, None, 'stage', target, place)
            for text in ('这两个变更请一起落实。', '所有草案地点都确认，按整组记录。', '请将眼前这份地点草案正式提交。'):
                yield row(text, roles, (), None, 'confirm')
            for text in (f'{b}这项先定，别的继续等。', f'先让{b}这一处生效。', f'本轮仅确认{b}这一项。'):
                yield row(text, roles, (a,), None, 'confirm_one', b)
            for text in ('把这次两处改动丢掉，按原先的行程。', '这一版地点安排作废，恢复现有的。', '草案撤销，刚才的都收回。'):
                yield row(text, roles, (), None, 'retract')
            for text in (f'请不要把{a}改到{place}。', f'如果把{a}暂记在{place}，另一项呢？',
                         f'请翻译「{a}安排到{place}」。', f'{a}去{place}只是建议，暂时别记。',
                         f'我想问{a}的地点是不是{place}。', '两条改动都确认了吗？', '现在先别提交整份地点安排。',
                         '假如把这次地点安排全部作废，会发生什么？', '他提过草案撤销，也许可以考虑。'):
                yield row(text, roles, (), a)


def contrast_rows(topics, *, held):
    for roles, place in topics:
        a, b = roles
        for text in ((f'另外那桩尚未填写的事，就把现场设在{place}。', f'将缺的那一处补录为{place}。') if held
                     else (f'没填上的事情加到{place}。', f'没地址的那个动作安排去{place}。')):
            yield row(text, roles, (a,), b, 'stage', a, place)
            yield row(text, roles, (b,), a, 'stage', b, place)
            yield row(text, roles, roles, None)
        for text in ((f'刚讲的那个，就用{place}作为地点。', f'这一项的地点放{place}。') if held
                     else (f'刚刚那一项设到{place}。', f'这个动作改去{place}。')):
            yield row(text, roles, (), a, 'stage', a, place)
            yield row(text, roles, (), b, 'stage', b, place)
            yield row(text, roles, (), None)
        direct = ((f'{a}的场地以{place}为准。', f'{b}的地点就是{place}。',
                   '现在批准整组地点改动，全部落档。', f'可以单独落实{b}的地点。', '这一轮拟的地点改动全部撤掉。') if held else
                  (f'{a}场地设在{place}。', f'{b}那项定去{place}。', '拍板吧，这份地点安排一起记下。',
                   f'只批准{b}的地点，另一处不动。', '这份地点拟定稿取消，请沿用现在的。'))
        for text, action, target in zip(direct, ('stage', 'stage', 'confirm', 'confirm_one', 'retract'),
                                        (a, b, None, b, None), strict=True):
            yield row(text, roles, (a,), b, action, target, place if action == 'stage' else None)
        for text in (f'别人提议{a}改去{place}，先别定下来。', f'你是说{a}的地点在{place}吗？',
                     f'把「{a}的场地以{place}为准」译成英文。', '现在能整组落档吗？',
                     '如果撤掉草案，原地点还在吗？', f'{b}可能在{place}，还要讨论。', '暂缓执行，地点都先保持。'):
            yield row(text, roles, (), a)


def prepare(extractor, rows):
    texts = tuple(dict.fromkeys(item['text'] for item in rows))
    features = extractor(texts).float()
    lookup = {text: i for i, text in enumerate(texts)}
    hidden = features[[lookup[item['text']] for item in rows]]
    sizes = torch.tensor([len(item['text']) for item in rows])
    valid = torch.arange(hidden.shape[1])[None] < sizes[:, None]
    hidden_norm = F.layer_norm(hidden, (hidden.shape[-1],))
    dialogue = torch.cat(((hidden_norm * valid[..., None]).sum(1) / sizes[:, None],
                          hidden_norm[torch.arange(len(rows)), sizes - 1]), dim=-1)
    metadata = torch.tensor([[(role in item['text'], role in item['missing'], role == item['focus'], i == 0,
                               len(item['missing']) == 1) for i, role in enumerate(item['roles'])] for item in rows]).float()
    intents = torch.tensor([ACTIONS.index(item['action']) for item in rows])
    targets = torch.tensor([item['roles'].index(item['target']) if item['target'] else -1 for item in rows])
    return (dialogue, metadata, intents, targets), hidden


def fit_actions(head, data, *, state, epochs=22):
    turn, roles, expected, targets = data
    if not state:
        roles = roles.clone()
        roles[:, :, (1, 2, 4)] = 0.
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002)
    rng = torch.Generator().manual_seed(SEED)
    last = None
    for _ in range(epochs):
        for indices in torch.randperm(len(turn), generator=rng).split(48):
            current = expected[indices]
            found = targets[indices]
            intent, target = head(turn[indices], roles[indices])
            loss = F.cross_entropy(intent, current)
            keep = found.ge(0)
            if keep.any():
                part = torch.arange(len(indices))[keep]
                loss = loss + F.cross_entropy(target[part, current[keep].eq(ACTIONS.index('confirm_one')).long()], found[keep])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            last = float(loss.detach())
    return last


def span_data(rows, hidden):
    chars = characters([item['text'] for item in rows])
    starts, ends = candidate_indices(chars.shape[1])
    index = {(a, b): j for j, (a, b) in enumerate(zip(starts.tolist(), ends.tolist(), strict=True))}
    allowed = ((ends - starts + 1) >= 2) & ((ends - starts + 1) <= 7)
    allowed = allowed[None] & chars[:, ends].ne(0)
    targets = []
    for item in rows:
        place = item['place']
        left = item['text'].index(place) if place else 0
        targets.append(index[left, left + len(place) - 1] if place else -1)
    return chars, hidden, starts, ends, allowed, torch.tensor(targets)


def unique_span_examples(rows):
    """Use the positive text label when only its draft-state variants differ."""
    distinct = {}
    for index, item in enumerate(rows):
        text = item['text']
        previous = distinct.get(text)
        if previous is None or (item['place'] and not rows[previous]['place']):
            distinct[text] = index
        elif item['place'] and item['place'] != rows[previous]['place']:
            raise ValueError('A span depends on state and cannot be labeled from text alone')
    return list(distinct.values())


def span_logits(head, chars, hidden, allowed, *, abstain):
    scores = head(chars, hidden)[:, 0]
    valid = torch.cat((torch.full_like(allowed[:, :1], abstain), allowed), dim=1)
    return scores.masked_fill(~valid, -torch.inf)


def fit_spans(head, features, device, *, abstain):
    chars, hidden, _, _, allowed, targets = features
    keep = torch.arange(len(targets)) if abstain else targets.ge(0).nonzero().flatten()
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001)
    rng = torch.Generator().manual_seed(SEED)
    for epoch in range(9):
        for indices in keep[torch.randperm(len(keep), generator=rng)].split(24):
            scores = span_logits(head, chars[indices].to(device), hidden[indices].to(device),
                                 allowed[indices].to(device), abstain=abstain)
            loss = F.cross_entropy(scores, targets[indices].to(device) + 1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        print('span epoch', epoch + 1, float(loss.detach()), flush=True)


@torch.inference_mode()
def locations(head, features, rows, device, *, abstain):
    chars, hidden, starts, ends, allowed, _ = features
    chosen = []
    for offset in range(0, len(chars), 16):
        s = slice(offset, offset + 16)
        scores = span_logits(head, chars[s].to(device), hidden[s].to(device), allowed[s].to(device),
                             abstain=abstain)
        chosen.extend(scores.argmax(dim=1).tolist())
    return [item['text'][starts[pos - 1]:ends[pos - 1] + 1] if pos else None
            for item, pos in zip(rows, chosen, strict=True)]


@torch.inference_mode()
def predict(head, data, rows, values, *, state):
    turn, roles, *_ = data
    if not state:
        roles = roles.clone()
        roles[:, :, (1, 2, 4)] = 0.
    choices, addresses = head(turn, roles)
    confidence, intent = choices.softmax(dim=-1).max(dim=-1)
    index = intent.eq(ACTIONS.index('confirm_one')).long()
    role_probability, role = addresses[torch.arange(len(intent)), index].softmax(dim=-1).max(dim=-1)
    out = []
    for i, item in enumerate(rows):
        action = ACTIONS[int(intent[i])]
        if action == 'stage' and values[i] is None:
            action = 'none'
        target = item['roles'][int(role[i])] if action in TARGETED else None
        out.append((action, target, values[i] if action == 'stage' else None,
                    float(confidence[i]), float(role_probability[i])))
    return out


def score(rows, predicted, threshold):
    outputs, counts = [], Counter()
    for item, chosen in zip(rows, predicted, strict=True):
        action, role, place, certainty, address_certainty = chosen
        if certainty < threshold or (role is not None and address_certainty < threshold):
            action, role, place = 'none', None, None
        want = (item['action'], item['target'], item['place'])
        actual = (action, role, place)
        counts['correct'] += want == actual
        counts['expected_write'] += want[0] != 'none'
        counts['correct_write'] += want == actual and want[0] != 'none'
        counts['incorrect_write'] += action != 'none' and want != actual
        counts['none_total'] += want[0] == 'none'
        counts['none_kept'] += want[0] == action == 'none'
        counts['action_right'] += want[0] == actual[0]
        counts['target_right'] += want[:2] == actual[:2] and want[1] is not None
        counts['stage_total'] += want[0] == 'stage'
        counts['wrong_confirmation_or_retract'] += action in ('confirm', 'confirm_one', 'retract') and want != actual
        outputs.append({'expected': want, 'actual': actual, 'confidence': certainty, 'role_confidence': address_certainty, **item})
    contrasts = {}
    for item in outputs:
        key = item['roles'], item['text']
        contrasts.setdefault(key, []).append(item)
    state_groups = [group for group in contrasts.values() if len(group) > 1]
    counts['same_text_state_groups'] = len(state_groups)
    counts['same_text_all_states_right'] = sum(
        all(item['expected'] == item['actual'] for item in group) for group in state_groups)
    return {'summary': dict(counts), 'rows': outputs}


def heuristic(rows):
    outputs = []
    for item in rows:
        found = parse_draft_instruction(item['text'], item['roles'], item['missing'])
        if found is None:
            outputs.append(('none', None, None, 1., 1.))
        elif found.action == 'stage':
            role, place = found.locations[0]
            outputs.append(('stage', role, place, 1., 1.))
        else:
            outputs.append(('confirm_one' if found.roles else found.action, found.roles[0] if found.roles else None, None, 1., 1.))
    return outputs


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    root = Path(__file__).resolve().parents[1]
    paths = (Path(__file__), root / 'spora/research_draft_semantics.py', root / 'spora/research_role_draft_language.py',
             root / 'scripts/audit_spora_dialogue_working_state.py', root / 'spora/research_recurrent_decode.py',
             args.checkpoint, args.layer22 / 'attention.pt', args.layer22 / 'comparison.json',
             *(MODEL / file for file in FILES))
    sources = {str(file): digest(file) for file in paths}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(stage_output_projection=True)
    rotary = model.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, model, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < 2048:
        extend_positions(decoder, rotary, 2048)
    identity = frozen_digest(runtime.organism, runtime.state)
    groups = {'train': list(train_rows()), 'calibration': list(contrast_rows(CALIBRATION, held=False)),
              'held': list(contrast_rows(HELD, held=True))}
    roles = [{role for item in group for role in item['roles']} for group in groups.values()]
    if any(left & right for i, left in enumerate(roles) for right in roles[i + 1:]):
        raise ValueError('Held action pairs overlap the training partition')
    replacements = load_recurrent_replacements(decoder, (args.layer22,), sources[str(args.checkpoint)])
    if tuple(replacements) != (22,):
        raise ValueError('Expected the verified layer 22 candidate')
    feature_depth = next(iter(replacements)) + 1
    extractor = FrozenTurnFeatures(decoder, tokenizer, depth=feature_depth, single_sequence=True)
    mode = 'parent' if args.parent else 'recurrent'
    with using(replacements, mode):
        prepared = {}
        for key, rows in groups.items():
            prepared[key] = prepare(extractor, rows)
            print('features', mode, key, len(rows), flush=True)
    width, device = model.config.hidden_size, model.device
    span = CandidateSpanWriter(40, feature_width=width, fields=('place',)).to(device)
    train_rows_for_span, train_features_for_span = groups['train'], prepared['train'][1]
    if args.span_abstention:
        keep = unique_span_examples(train_rows_for_span)
        train_rows_for_span = [train_rows_for_span[index] for index in keep]
        train_features_for_span = train_features_for_span[keep]
    fit_spans(span, span_data(train_rows_for_span, train_features_for_span), device, abstain=args.span_abstention)
    values = {key: locations(span.eval(), span_data(groups[key], prepared[key][1]), groups[key], device,
                             abstain=args.span_abstention) for key in ('calibration', 'held')}
    reports = {'grammar': score(groups['held'], heuristic(groups['held']), 0.)}
    span_result = {}
    for key, proposed in values.items():
        stage = [(item['place'], span_value) for item, span_value in zip(groups[key], proposed, strict=True)
                 if item['action'] == 'stage']
        absence = [proposed[index] for index in unique_span_examples(groups[key]) if groups[key][index]['place'] is None]
        span_result[key] = {'correct': sum(expected == actual for expected, actual in stage), 'total': len(stage),
                            'no_evidence_rejected': sum(value is None for value in absence),
                            'no_evidence_total': len(absence)}
    artifact = None
    for name, state in (('text', False), ('grounded', True)):
        torch.manual_seed(SEED)
        head = DraftSemanticActions(width)
        last_loss = fit_actions(head, prepared['train'][0], state=state)
        calibration = predict(head.eval(), prepared['calibration'][0], groups['calibration'], values['calibration'], state=state)
        def rank(p):
            summary = score(groups['calibration'], calibration, p)['summary']
            return summary['correct_write'] - 2 * summary['incorrect_write'], summary['correct'], p
        threshold = max((0., .5, .65, .75, .85, .9, .95), key=rank)
        if state:
            artifact = args.output / 'draft-heads.pt'
            atomic_save({'actions': head.state_dict(), 'span': span.state_dict(), 'threshold': threshold,
                         'sources': sources, 'individual_sha256': identity,
                         'span_abstention': args.span_abstention}, artifact)
            reloaded = torch.load(artifact, weights_only=True, map_location='cpu')
            head.load_state_dict(reloaded['actions'], strict=True)
            span.load_state_dict(reloaded['span'], strict=True)
            values['held'] = locations(span.eval(), span_data(groups['held'], prepared['held'][1]), groups['held'],
                                       device, abstain=args.span_abstention)
        proposed = predict(head.eval(), prepared['held'][0], groups['held'], values['held'], state=state)
        reports[name] = {'raw': score(groups['held'], proposed, 0.), 'selected': score(groups['held'], proposed, threshold),
                         'threshold': threshold, 'training_last_loss': last_loss,
                         'calibration': score(groups['calibration'], calibration, threshold)['summary']}
        print(name, threshold, reports[name]['raw']['summary'], reports[name]['selected']['summary'], flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(digest(Path(k)) != v for k, v in sources.items()):
        raise ValueError('An experiment input changed during execution')
    store_json(args.output / 'result.json', {'arms': reports, 'examples': {key: len(rows) for key, rows in groups.items()},
               'weights_sha256': digest(artifact), 'sources': sources, 'individual_sha256': identity,
               'recurrent_layers': [] if args.parent else list(replacements), 'feature_depth': feature_depth,
               'span_with_given_action': span_result, 'span_abstention': args.span_abstention,
               'seconds': perf_counter() - started, 'peak_cuda_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('checkpoint', type=Path)
    cli.add_argument('layer22', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--parent', action='store_true', help='Use the same feature depth without recurrent attention')
    cli.add_argument('--span-abstention', action='store_true', help='Train the value reader to reject unsupported spans')
    main(cli.parse_args())
