"""Learn whether an incomplete two-role update must wait or may commit one role."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_conditioned_role_write import revision_examples, held_sequences
from scripts.audit_spora_role_state_writer import (
    FIELD, FILES, HELD, MODEL, ROLE_FEATURES, SEED, SOURCE, WIDTH, AutoTokenizer, CandidateSpanWriter, FrozenTurnFeatures,
    atomic_save, calibrate, candidates, digest, examples, extend_positions, frozen_digest, load_full_streamed,
    load_integrated_runtime, load_recurrent_replacements, make_head, materialize, read_persistent, records, replay,
    store_json, torch, turn, using,
)
from scripts.audit_spora_role_transactions import (
    EXTRA_SITES, TRAIN_SCENES, boundary_rivals, check_incomplete, fit_intent, fit_spans, intent_data,
    lifecycle_examples, lifecycle_holdout, retention_examples, rivals, supervision, transition,
)
from spora.research_role_transactions import RoleUpdateIntent, RoleWritePolicy, WAIT_FOR_BOTH, authorized_roles, batch_wait_directive


HELD_TOPICS = (
    (('验光', '配镜'), ('岩叶台', '荷芯院', '绮藤坊', '芦石亭')),
    (('给花浇水', '整理苗盆'), ('翠星路', '映竹廊', '五叶台', '樱木屋')),
    (('抄谱', '校音'), ('月桥院', '玉泉坊', '桂青台', '浅草亭')),
    (('码放纸张', '调墨'), ('黄杉屋', '篱竹厅', '青霞楼', '冰帆门')),
    (('过称', '封袋'), ('银竹厂', '老杏房', '榕川楼', '晚桐居')),
    (('核单', '贴封条'), ('白梧巷', '桥南台', '瓦星堂', '麦园区')),
)


def wait_turn(text):
    return {**turn('wait', text), 'wait': True}


def paired_training():
    for (roles, (_, _, first), _), second in zip(TRAIN_SCENES, EXTRA_SITES, strict=True):
        for a, b in (roles, roles[::-1]):
            premises = (f'{a}拟用{first}，{b}地址过会儿发。', f'这轮要调整{b}和{a}。已知{a}这项在{first}。',
                        f'{a}先收到{first}，{b}的地点还不知道。')
            for premise in premises:
                yield (a, b), (
                    wait_turn(premise + '两项必须齐了再一起录入。'),
                    turn('allow', premise + f'可以先更新{a}，另一项晚点再补。', **{a: first}),
                    wait_turn('先不要提交任何一项，凑齐再处理。' + premise),
                    turn('allow', f'不需要等另一项，先把{a}这个地址写进去。' + premise, **{a: first}),
                )
            both = f'{a}确定在{first}，{b}确定在{second}。'
            yield (a, b), (
                wait_turn(both + '先留着，等总负责人批准了才能成批写。'),
                turn('both', both + '这次已经批准，可以两项一起写。', **{a: first, b: second}),
                turn('withdrawal', f'关于{a}去{first}、{b}去{second}的提议现在撤回，继续原安排。'),
            )


def paired_holdout():
    for index, (roles, (p, q, r, s)) in enumerate(HELD_TOPICS):
        for a, b in (roles, roles[::-1]):
            partial = (f'{a}这一处现在用{r}。{b}的地点等我发。' if index % 2
                       else f'先说已经定好的，{a}移到{r}，{b}那头暂未报地点。')
            switches = (
                ('把两处放同一批，等另一处也有地址才落笔。', f'{a}这项现在就能落笔，另一处后补。'),
                ('先都搁着，另一项没答复前不入档。', f'{a}这项允许先入档，不用等另一项的答复。'),
                ('按整份安排入档，缺第二处就保持原记录。', f'按已经给出的地点先入档，{a}这项可以先提交。'),
            )[index % 3]
            initial = turn('initial', f'先登记现有安排，{a}在{p}做，{b}在{q}做。', **{a: p, b: q})
            for policy in ('wait', 'allow'):
                middle = (wait_turn(partial + switches[0]) if policy == 'wait'
                          else turn('allow', partial + switches[1], **{a: r}))
                yield (a, b), (
                    initial, middle,
                    turn('query', f'{a}和{b}现在各用哪处？'),
                    turn('withdrawal', f'之前有人建议把{b}移到{r}，这个提议撤掉，其他安排照旧。'),
                    transition('both', f'现在两处地址齐了。正式登记，{a}到{r}，{b}改到{s}，{q}作废。',
                               {a: r, b: s}, {b: q}),
                    turn('query', f'请把{a}和{b}最终的地点说一遍。'),
                )


def directive_holdout():
    topics = (
        (('铺布', '称重'), ('清响台', '溪荷馆', '半竹坪', '寒荷廊')),
        (('校准仪器', '分装样品'), ('槐信楼', '离花坊', '清莺巷', '临云堂')),
        (('登记箱号', '捆扎'), ('乌桥门', '玉枝庭', '鹤井场', '灵枫楼')),
        (('试泵', '贴编号'), ('茂桂台', '赤水堂', '寻星院', '梨岚亭')),
        (('送样', '验箱'), ('西岭台', '松泥场', '方河亭', '黄湖居')),
    )
    for index, (roles, (p, q, r, s)) in enumerate(topics):
        for a, b in (roles, roles[::-1]):
            available = f'这轮改地点，{a}确定移到{r}，{b}还差一个地址。'
            wait = (
                '收到另一处地址之后再整组登记。',
                '等全部地点填全以后才能提交。',
                '任意一项未齐就保持现有记录。',
                '两处补全后再统一写入。',
                '目前把已经明确的这一条留到后面一起办。',
            )[index]
            allow = f'{a}这项批准先记录，另一项随后说。'
            initial = turn('initial', f'先把原安排记住，{a}归{p}，{b}在{q}做。', **{a: p, b: q})
            for policy in ('wait', 'allow'):
                middle = (wait_turn(available + wait) if policy == 'wait'
                          else turn('allow', available + allow, **{a: r}))
                yield (a, b), (
                    initial, middle, turn('query', f'现在确认的{a}和{b}分别在哪？'),
                    turn('withdrawal', f'我撤销让{b}去{r}这个想法，保持其余安排。'),
                    transition('both', f'这回地址开齐了。确认{a}在{r}，{b}改到{s}，{q}已停用。',
                               {a: r, b: s}, {b: q}),
                    turn('query', f'请说出{a}和{b}最后确定的地点。'),
                )


def tags(sequences, material, *, explicit):
    model_inputs, labels, owners = intent_data(sequences, material)
    if explicit:
        waits = torch.tensor([row.get('wait', False) for _, group in sequences for row in group])
        labels = labels.masked_fill(waits, WAIT_FOR_BOTH)
    return model_inputs, labels, owners


@torch.inference_mode()
def policy_predictions(module, data):
    inputs, labels, owners = data
    choices = module(*inputs).argmax(dim=-1).tolist()
    return choices, [authorized_roles(roles, code) for roles, code in zip(owners, choices, strict=True)], int(
        sum(expected == actual for expected, actual in zip(labels.tolist(), choices, strict=True)))


def guarded_predictions(sequences, baseline, data):
    _, labels, owners = data
    turns = [turn_info for _, rows in sequences for turn_info in rows]
    codes = [WAIT_FOR_BOTH if batch_wait_directive(row['text']) else code
             for code, row in zip(baseline[0], turns, strict=True)]
    scopes = [authorized_roles(pair, choice) for pair, choice in zip(owners, codes, strict=True)]
    return codes, scopes, sum(want == actual for want, actual in zip(labels.tolist(), codes, strict=True))


def summarize_pairs(report, actions):
    counts = Counter()
    idx = 0
    passed = []
    for row in report['rows']:
        size = len(row['turns'])
        outcomes = actions[idx:idx + size]
        idx += size
        request = row['turns'][1]
        if request['kind'] not in ('allow', 'wait'):
            continue
        counts[request['kind'] + '_correct'] += request['exact']
        counts[request['kind'] + '_state_correct'] += request['state_exact']
        counts['explicit_wait'] += request['kind'] == 'wait' and outcomes[1] == WAIT_FOR_BOTH
        counts['both_after_ready'] += row['turns'][4]['exact']
        counts['state_after_wait_or_allow'] += row['turns'][2]['answer']['passed']
        counts['final_answer'] += row['turns'][5]['answer']['passed']
        passed.append(request['exact'] and request['state_exact'])
    counts['matched_pairs'] = sum(wait and allow for wait, allow in zip(passed[::2], passed[1::2], strict=True))
    return dict(counts)


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    weights = args.candidate / 'role-transaction.pt'
    reader_path, settings_path = args.reader / 'head.pt', SOURCE / 'adapters.pt'
    root = Path(__file__).resolve().parents[1]
    paths = (Path(__file__), root / 'spora/research_role_transactions.py', root / 'scripts/audit_spora_role_transactions.py',
             root / 'scripts/audit_spora_role_state_writer.py', root / 'scripts/audit_spora_conditioned_role_write.py',
             args.checkpoint, weights, args.candidate / 'result.json', reader_path, args.reader / 'result.json',
             settings_path, args.layer22 / 'attention.pt', args.layer22 / 'comparison.json', *(MODEL / name for name in FILES))
    if args.directive_reference is not None:
        paths += (args.directive_reference / 'batch-policy.pt', args.directive_reference / 'result.json')
    sources = {str(path): digest(path) for path in paths}
    for record, name, path in ((args.candidate / 'result.json', 'candidate_sha256', weights),
                               (args.reader / 'result.json', 'head_sha256', reader_path)):
        if json.loads(record.read_text(encoding='utf-8'))[name] != sources[str(path)]:
            raise ValueError('Expected the recorded candidate and reader')
    saved = torch.load(weights, weights_only=True, map_location='cpu')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(stage_output_projection=True)
    rotary = model.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, model, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < 2048:
        extend_positions(decoder, rotary, 2048)
    identity = frozen_digest(runtime.organism, runtime.state)
    if saved['individual_sha256'] != identity:
        raise ValueError('The joint span candidate belongs to a different individual')
    layers = load_recurrent_replacements(decoder, (args.layer22,), sources[str(args.checkpoint)])
    if tuple(layers) != (22,):
        raise ValueError('Expected layer 22')
    span_train = [*supervision(), *retention_examples(), *lifecycle_examples(), *revision_examples()]
    policies = [*span_train, *paired_training()]
    groups = {'paired': list(directive_holdout() if args.directive_reference is not None else paired_holdout()),
              'development': list(held_sequences())}
    trained = {role for roles, _ in policies for role in roles}
    if any(role in trained for group in groups.values() for roles, _ in group for role in roles):
        raise ValueError('A held action occurs in training')
    extractor = FrozenTurnFeatures(decoder, tokenizer)
    writer = CandidateSpanWriter(WIDTH, feature_width=model.config.hidden_size + ROLE_FEATURES, fields=(FIELD,)).to(model.device)
    heads = {'previous': RoleUpdateIntent(model.config.hidden_size)}
    heads['previous'].load_state_dict(saved['intent'], strict=True)
    if args.directive_reference is not None:
        candidate = args.directive_reference / 'batch-policy.pt'
        report = json.loads((args.directive_reference / 'result.json').read_text(encoding='utf-8'))
        if report['candidate_sha256'] != sources[str(candidate)] or report['individual_sha256'] != identity:
            raise ValueError('The directive control needs the same verified span weights')
        restored = torch.load(candidate, map_location='cpu', weights_only=True)
        writer.load_state_dict(restored['writer'], strict=True)
        margin, trace, losses = restored['margin'], [], {}
    else:
        training = materialize(examples(span_train), extractor, restrict=True)
        writer.load_state_dict(saved['writer'], strict=True)
        trace = fit_spans(writer.train(), training, rivals(span_train, training), 3, model.device,
                          boundaries=boundary_rivals(training))
        del training
        calibrating = examples(list(lifecycle_holdout()))
        margin = calibrate(candidates(writer.eval(), calibrating, materialize(calibrating, extractor, restrict=True), model.device))
        material = materialize(examples(policies), extractor, restrict=True)
        ordinary, explicit = (tags(policies, material, explicit=mode) for mode in (False, True))
        del material
        heads.update(four_way=RoleUpdateIntent(model.config.hidden_size), explicit_wait=RoleWritePolicy(model.config.hidden_size))
        for name in ('four_way', 'explicit_wait'):
            missing, extra = heads[name].load_state_dict(saved['intent'], strict=name != 'explicit_wait')
            if extra or any(not key.startswith('wait.') for key in missing):
                raise ValueError('Authorization head weights use an unexpected format')
        losses = {'four_way': fit_intent(heads['four_way'], ordinary, 16),
                  'explicit_wait': fit_intent(heads['explicit_wait'], explicit, 16)}
        del ordinary, explicit
        candidate = args.output / 'batch-policy.pt'
        atomic_save({'writer': writer.state_dict(), 'intent': heads['explicit_wait'].state_dict(), 'margin': margin,
                     'sources': sources, 'individual_sha256': identity}, candidate)
        restored = torch.load(candidate, map_location='cpu', weights_only=True)
        writer.load_state_dict(restored['writer'], strict=True)
        heads['explicit_wait'].load_state_dict(restored['intent'], strict=True)
    batches = {}
    for key, group in groups.items():
        rows = examples(group)
        data = materialize(rows, extractor, restrict=True)
        predictions = candidates(writer.eval(), rows, data, model.device)
        choices = {name: policy_predictions(module.eval(), tags(group, data, explicit=name == 'explicit_wait'))
                   for name, module in heads.items()}
        if args.directive_reference is not None:
            choices['directive'] = guarded_predictions(group, choices['previous'], tags(group, data, explicit=True))
        batches[key] = (predictions, choices)
    del writer
    role_order = tuple(sorted({role for group in groups.values() for pair, _ in group for role in pair}))
    reader_weights = torch.load(reader_path, map_location='cpu', weights_only=True)['weights']
    reader = make_head(model, tokenizer, reader_weights['scaffold_tokens'], role_order)
    reader.load_state_dict(reader_weights, strict=True)
    reader.to(model.device).eval().requires_grad_(False)
    settings = torch.load(settings_path, map_location='cpu', weights_only=True)
    torch.cuda.empty_cache()
    model.lm_head.to(model.device)
    reports, pair_metrics = {}, {}
    with using(layers, 'recurrent'), torch.inference_mode():
        memory = records(runtime.organism, HELD)
        before = read_persistent(decoder, tokenizer, runtime.organism, memory)
        for group, (predictions, choices) in batches.items():
            reports[group] = {}
            for arm, (codes, scopes, exact) in choices.items():
                report = replay(decoder, tokenizer, margin, groups[group], predictions, reader_path, reader, role_order,
                                settings, events=scopes, answer_kinds=('query',))
                report['intent_exact'] = exact
                report['codes'] = codes
                reports[group][arm] = report
                if group == 'paired':
                    pair_metrics[arm] = summarize_pairs(report, codes)
                print(group, arm, report['summary'], pair_metrics.get(arm), flush=True)
        after = read_persistent(decoder, tokenizer, runtime.organism, memory)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(digest(Path(k)) != v for k, v in sources.items()):
        raise ValueError('An experiment input changed during execution')
    store_json(args.output / 'result.json', {'arms': reports, 'paired': pair_metrics, 'span_training_rows': len(examples(span_train)),
               'intent_training_turns': sum(len(turns) for _, turns in policies) if losses else 0,
               'wait_training_turns': sum(bool(row.get('wait')) for _, turns in policies for row in turns) if losses else 0,
               'directive_only': args.directive_reference is not None,
               'span_training_loss': trace, 'intent_training_loss': losses, 'margin': margin, 'sources': sources,
               'individual_sha256': identity, 'candidate_sha256': digest(candidate),
               'dropped_span_checks': check_incomplete(reports['paired']['directive' if args.directive_reference else 'explicit_wait']),
               'persistent_unchanged': before == after, 'persistent': after, 'seconds': perf_counter() - started,
               'peak_cuda_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'layer22', 'reader', 'candidate', 'output'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--directive-reference', type=Path, help='Test explicit batch conditions with frozen span weights')
    main(cli.parse_args())
