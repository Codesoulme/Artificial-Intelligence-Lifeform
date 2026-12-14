"""Measure same-fact operation contrasts on the frozen SPORA layer-22 route."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from torch.nn import functional as F

from scripts.audit_spora_draft_semantics import (
    ACTIONS, CALIBRATION, HELD, TRAIN, FILES, MODEL, SEED, AutoTokenizer, CandidateSpanWriter,
    DraftSemanticActions, FrozenTurnFeatures, atomic_save, contrast_rows, digest, extend_positions, frozen_digest,
    heuristic, load_full_streamed, load_integrated_runtime, load_recurrent_replacements, locations, predict,
    prepare, row, score, span_data, store_json, torch, train_rows, using,
)


from scripts.spora_draft_direction_data import direction_rows, replay_transactions
from spora.research_draft_semantics import FactorizedDraftActions


EXTRA_DEV = (
    (('查库', '理票'), '楠禾亭'), (('塑封', '盖章'), '九槐堂'),
    (('制图', '审片'), '锦川台'), (('售券', '挂旗'), '溪舟馆'),
)
EXTRA_HELD = (
    (('清点仪表', '标记电缆'), '松岚院'), (('哨检', '摆椅'), '锦鱼坊'),
    (('登车', '分发耳机'), '荻风站'), (('贴铭牌', '验轮'), '青盐厅'),
    (('扣弦', '调光'), '鸢尾台'), (('抄表', '收证'), '丹水馆'),
    (('检票根', '换背景'), '竹溪棚'), (('挂钟', '复核清单'), '绿篱廊'),
)

# Each family retains one action and one place in all six rows. Variants differ in authorization.
LABELS = ('stage', 'confirm_one', 'confirm', 'retract', 'none', 'none')
FAMILIES = {
    'train': (
        ('把{a}先填在{place}，先别生效。',
         '{a}在{place}这一项先确认，其他暂缓。',
         '{a}在{place}，连同另一项草案一起确认。',
         '把{a}在{place}这份地点提案撤回，原记录照旧。',
         '有人提议{a}在{place}，目前仅转述。',
         '能不能把{a}先填在{place}？先别记。'),
        ('{a}放到{place}，给草案补一笔。',
         '{a}放到{place}就单独定稿。',
         '{a}放到{place}这条和另一条都已核实，整份提交。',
         '{a}放到{place}的方案取消，继续原来的。',
         '如果说{a}放到{place}就单独定稿，会怎样？',
         '抄一下这句话：{a}放到{place}，给草案补一笔。'),
        ('这次{a}的地点是{place}，暂存一下。',
         '这次{a}的地点是{place}，只落实这项。',
         '这次{a}的地点是{place}，两项现在都落实。',
         '这次{a}的地点是{place}的打算作废，撤销本次改动。',
         '这次{a}的地点是{place}，只是一个候选，不提交。',
         '别整组落实「{a}的地点是{place}」这个草案。'),
        ('给{a}留个草稿位置：{place}。',
         '{place}已经核准，仅让{a}这一处生效。',
         '核准了{place}，{a}这一项与另一项同时定下。',
         '{place}那份草案不用了，{a}按原计划。',
         '小张说「{place}已经核准，仅让{a}这一处生效」，我是在转达他说的话。',
         '把「给{a}留个草稿位置：{place}」改写一下。'),
    ),
    'calibration': (
        ('{a}用{place}，先写在待定稿里。',
         '{a}用{place}，就这一个地点可以落档。',
         '{a}用{place}，整套地点安排一块批准。',
         '{a}用{place}的草稿这一版不要了。',
         '前台讲过{a}用{place}，还不算决定。',
         '把「{a}用{place}，整套地点安排一块批准」翻成英文。'),
        ('在{place}{a}，先留在草案上。',
         '在{place}{a}的这条先定，剩下的等答复。',
         '在{place}{a}已经定了，另一条也一起生效。',
         '收回在{place}{a}的那份计划，按老地点走。',
         '在{place}{a}的事只是在征求意见。',
         '你觉得在{place}{a}的这条能先定吗？'),
    ),
    'held': (
        ('把{a}这一格先改成{place}，我随后再拍板。',
         '{a}在{place}可以开始按新地点安排，其余不动。',
         '{a}在{place}，另外那处也按草案走，两项一起过。',
         '{a}在{place}这套先前拟的方案就到此为止，两项都按老版本。',
         '得先说明，「{a}在{place}可以开始按新地点安排」是同事原话。',
         '把{a}改成{place}是一个选项，等通知再动。'),
        ('{place}先挂到{a}那项名下，还得审核。',
         '只敲定{a}去{place}，另一项暂缓执行。',
         '{a}去{place}按这版办，另一条也直接通过。',
         '{a}去{place}那份新安排别用了，丢掉整个草案。',
         '先照抄「只敲定{a}去{place}，另一项暂缓执行」。',
         '要是只敲定{a}去{place}，另一项怎么办？'),
        ('{a}这边拟在{place}办，帮我先补到草案。',
         '{a}这边在{place}办已获许可，就它先生效。',
         '{a}这边在{place}办已获许可，整个方案开始执行。',
         '{a}在{place}这笔拟定，连同另一笔一并收掉。',
         '别采纳「{a}这边在{place}办，整个方案开始执行」。',
         '我只是问问，这版{a}在{place}办的安排能撤掉吗？'),
    ),
}


def grouped_rows(topics, family):
    groups = []
    for roles, place in topics:
        for order in (roles, roles[::-1]):
            for variants in FAMILIES[family]:
                groups.append([
                    row(pattern.format(a=order[0], place=place), order, (), order[1], label,
                        order[0] if label in ('stage', 'confirm_one') else None,
                        place if label == 'stage' else None)
                    for pattern, label in zip(variants, LABELS, strict=True)
                ])
    return groups


def flatten(groups):
    return [item for group in groups for item in group]


def fit(head, paired, replay, *, contrast):
    turns, roles, labels, targets = paired
    size = len(LABELS)
    replay_turns, replay_roles, replay_labels, replay_targets = replay
    group_rows = torch.arange(len(turns)).view(-1, size)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0006)
    rng = torch.Generator().manual_seed(SEED)
    summary = []
    for _ in range(12):
        costs = []
        for groups in torch.randperm(len(group_rows), generator=rng).split(8):
            indices = group_rows[groups].flatten()
            prior = torch.randint(len(replay_turns), (len(indices),), generator=rng)
            utterances = torch.cat((turns[indices], replay_turns[prior]))
            addresses = torch.cat((roles[indices], replay_roles[prior]))
            expected = torch.cat((labels[indices], replay_labels[prior]))
            wanted = torch.cat((targets[indices], replay_targets[prior]))
            intent, targets_by_action = head(utterances, addresses)
            chosen = wanted.ge(0)
            action_index = expected[chosen].eq(ACTIONS.index('confirm_one')).long()
            loss = F.cross_entropy(intent, expected) + F.cross_entropy(
                targets_by_action[chosen, action_index], wanted[chosen])
            if contrast:
                paired_logits = intent[:len(indices)].view(-1, size, len(ACTIONS))
                labels_by_group = labels[indices].view(-1, size)
                own = paired_logits.gather(-1, labels_by_group.unsqueeze(-1)).squeeze(-1)
                rival = paired_logits.gather(-1, labels_by_group[:, None].expand(-1, size, -1))
                gap = own[:, :, None] - rival
                changed = labels_by_group[:, :, None] != labels_by_group[:, None, :]
                loss = loss + 0.35 * F.softplus(1 - (gap + gap.transpose(1, 2))[changed] / 2).mean()
            if not bool(torch.isfinite(loss)):
                raise ValueError('Nonfinite operation loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            costs.append(float(loss.detach()))
        summary.append(sum(costs) / len(costs))
    return summary


def counters(result, *, grouped):
    rows = result['rows']
    summary = result['summary']
    by_action = {label: Counter(expected=0, exact=0, operation=0) for label in ACTIONS}
    for item in rows:
        expected, actual = item['expected'], item['actual']
        counts = by_action[expected[0]]
        counts['expected'] += 1
        counts['operation'] += expected[0] == actual[0]
        counts['exact'] += expected == actual
    if grouped:
        size = len(LABELS)
        summary['operation_groups'] = len(rows) // size
        summary['complete_operations'] = sum(
            all(item['expected'][0] == item['actual'][0] for item in rows[i:i + size])
            for i in range(0, len(rows), size))
        summary['complete_groups'] = sum(
            all(item['expected'] == item['actual'] for item in rows[i:i + size])
            for i in range(0, len(rows), size))
    result['by_action'] = by_action
    return result


def evaluate(rows, predicted, threshold, *, grouped):
    return counters(score(rows, predicted, threshold), grouped=grouped)


def make_operation_head(width, name):
    return FactorizedDraftActions(width) if name == 'factorized' else DraftSemanticActions(width)


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    root = Path(__file__).resolve().parents[1]
    source_weights = args.initial / 'draft-heads.pt'
    previous_result = args.initial / 'result.json'
    paths = (Path(__file__), root / 'scripts/audit_spora_draft_semantics.py', root / 'spora/research_draft_semantics.py',
             args.checkpoint, args.layer22 / 'attention.pt', args.layer22 / 'comparison.json', source_weights,
             previous_result, *(MODEL / file for file in FILES))
    if args.factorized:
        paths += (root / 'scripts/spora_draft_direction_data.py', root / 'spora/research_role_drafts.py')
    sources = {str(file): digest(file) for file in paths}
    previous = json.loads(previous_result.read_text(encoding='utf-8'))
    if previous['recurrent_layers'] != [22] or previous['feature_depth'] != 23:
        raise ValueError('Expected the audited layer-22 draft head')
    if previous['weights_sha256'] != sources[str(source_weights)]:
        raise ValueError('Initial draft weights differ from the verified file')
    saved = torch.load(source_weights, map_location='cpu', weights_only=True)
    prior_assets = {Path(path).resolve(): checksum for path, checksum in saved['sources'].items()}
    for file in (args.checkpoint, args.layer22 / 'attention.pt', *(MODEL / file for file in FILES)):
        if prior_assets[file.resolve()] != sources[str(file)]:
            raise ValueError(f'Initial draft head used different weights for {file}')

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(stage_output_projection=True)
    rotary = model.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, model, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < 2048:
        extend_positions(decoder, rotary, 2048)
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != saved['individual_sha256']:
        raise ValueError('The draft head belongs to a different individual')
    replacements = load_recurrent_replacements(decoder, (args.layer22,), sources[str(args.checkpoint)])
    if tuple(replacements) != (22,):
        raise ValueError('Expected one recurrent replacement at layer 22')

    examples = {
        'train': flatten(grouped_rows(TRAIN, 'train')),
        'replay': list(train_rows()),
        'calibration': flatten(grouped_rows(EXTRA_DEV, 'calibration')),
        'calibration_replay': list(contrast_rows(CALIBRATION, held=False)),
        'held': flatten(grouped_rows(EXTRA_HELD, 'held')),
        'retention': list(contrast_rows(HELD, held=True)),
    }
    if args.factorized:
        examples['previous_challenge'] = examples['held']
        for key in ('train', 'calibration', 'held'):
            examples[key] = direction_rows(row, TRAIN, key)
    held_keys = ('held', 'retention', 'previous_challenge') if args.factorized else ('held', 'retention')
    partition = (('train', 'replay'), ('calibration', 'calibration_replay'), held_keys)
    roles = [{role for key in names for item in examples[key] for role in item['roles']} for names in partition]
    places = [{item['place'] for key in names for item in examples[key] if item['place']} for names in partition]
    if any(left & right for types in (roles, places) for i, left in enumerate(types) for right in types[i + 1:]):
        raise ValueError('Role or place leaked across partitions')

    feature_depth = 23
    width, device = model.config.hidden_size, model.device
    span = CandidateSpanWriter(40, feature_width=width, fields=('place',)).to(device).eval().requires_grad_(False)
    span.load_state_dict(saved['span'], strict=True)
    extractor = FrozenTurnFeatures(decoder, tokenizer, depth=feature_depth, single_sequence=True)
    prepared, proposed_values = {}, {}
    with using(replacements, 'recurrent'):
        for key, rows in examples.items():
            prepared[key], hidden = prepare(extractor, rows)
            if key not in ('train', 'replay'):
                proposed_values[key] = locations(span, span_data(rows, hidden), rows, device, abstain=False)
            del hidden
            print('features', key, len(rows), flush=True)

    grouped_keys = {'held', 'previous_challenge'}
    results = {'grammar': {key: evaluate(examples[key], heuristic(examples[key]), 0., grouped=key in grouped_keys)
                           for key in held_keys}}
    artifact_path = args.output / 'operations.pt'
    arms = {}
    active_arms = ('initial', 'pointwise', 'factorized') if args.factorized else ('initial', 'pointwise', 'contrast')
    for name in active_arms:
        torch.manual_seed(SEED)
        head = make_operation_head(width, name)
        if name == 'factorized':
            shared = {key: value for key, value in saved['actions'].items() if not key.startswith('intent.')}
            missing, unexpected = head.load_state_dict(shared, strict=False)
            if len(missing) != 6 or unexpected:
                raise ValueError('Unexpected factorized initialization')
        else:
            head.load_state_dict(saved['actions'], strict=True)
        trace = [] if name == 'initial' else fit(head, prepared['train'], prepared['replay'], contrast=name == 'contrast')
        head.eval()
        dev_keys = ('calibration', 'calibration_replay')
        dev = {key: predict(head, prepared[key], examples[key], proposed_values[key], state=True)
               for key in dev_keys}

        def rank(threshold):
            summaries = [score(examples[key], dev[key], threshold)['summary'] for key in dev_keys]
            return (sum(s['correct_write'] - 2 * s['incorrect_write'] for s in summaries),
                    sum(s['correct'] for s in summaries), threshold)

        threshold = max((0., .5, .65, .75, .85, .9, .95), key=rank)
        if name != 'initial':
            arms[name] = {'weights': head.state_dict(), 'threshold': threshold, 'loss': trace}
        results[name] = {'threshold': threshold, 'fixed_threshold': saved['threshold'], 'trace': trace}
        for key in held_keys:
            predicted = predict(head, prepared[key], examples[key], proposed_values[key], state=True)
            results[name][key] = {
                'selected': evaluate(examples[key], predicted, threshold, grouped=key in grouped_keys),
                'fixed': evaluate(examples[key], predicted, saved['threshold'], grouped=key in grouped_keys),
            }
            if args.factorized:
                for evaluation in results[name][key].values():
                    evaluation['transactions'] = replay_transactions(evaluation['rows'])
            print(name, key, threshold, results[name][key]['selected']['summary'], flush=True)

    atomic_save({'arms': arms, 'feature_depth': feature_depth, 'sources': sources,
                 'individual_sha256': identity}, artifact_path)
    replayed = torch.load(artifact_path, weights_only=True, map_location='cpu')['arms']
    for name, record in replayed.items():
        head = make_operation_head(width, name)
        head.load_state_dict(record['weights'], strict=True)
        predicted = predict(head.eval(), prepared['held'], examples['held'], proposed_values['held'], state=True)
        replayed_evaluation = evaluate(examples['held'], predicted, record['threshold'], grouped=True)
        if args.factorized:
            replayed_evaluation['transactions'] = replay_transactions(replayed_evaluation['rows'])
        if replayed_evaluation != results[name]['held']['selected']:
            raise ValueError('Replayed operation predictions differ')
    if identity != frozen_digest(runtime.organism, runtime.state) or any(digest(Path(k)) != v for k, v in sources.items()):
        raise ValueError('An experiment input changed during execution')
    span_exact = {key: sum(item['place'] == value for item, value in zip(examples[key], proposed_values[key], strict=True)
                           if item['place'] is not None) for key in held_keys}
    store_json(args.output / 'result.json', {'arms': results, 'examples': {key: len(rows) for key, rows in examples.items()},
               'span_exact_when_labeled': span_exact, 'weights_sha256': digest(artifact_path),
               'sources': sources, 'individual_sha256': identity, 'seconds': perf_counter() - started,
               'peak_cuda_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'layer22', 'initial', 'output'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--factorized', action='store_true', help='Compare independent authority, direction and scope')
    main(cli.parse_args())
