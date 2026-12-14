"""Measure location ranks and test reranking against the actual prior tensor state."""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_role_state_writer import (
    FIELD, FILES, HELD, MODEL, ROLE_FEATURES, SOURCE, WIDTH, AutoTokenizer, CandidateSpanWriter, FrozenTurnFeatures,
    digest, examples, extend_positions, frozen_digest, load_full_streamed, load_integrated_runtime,
    load_recurrent_replacements, make_head, materialize, read_persistent, records, replay, span_logits, store_json,
    tokens, torch, turn, using,
)
from scripts.audit_spora_role_transactions import check_incomplete, decisions, fresh_holdout, intent_data, lifecycle_holdout, transition
from spora.research_role_transactions import RoleUpdateIntent, complete_role_writes, rank_role_spans


SCENES = (
    (('擦窗', '贴膜'), ('雾沙堂', '梨湖站', '木雁厅', '兰桥园')),
    (('编排座位', '检查设备'), ('鲤石园', '橙林楼', '硖谷台', '烟木房')),
    (('量布', '缝边'), ('星杨巷', '红莺馆', '蒲枝亭', '安湖阁')),
    (('打孔', '覆膜'), ('轻波坊', '梨星楼', '杨江台', '槐花阁')),
    (('发放资料', '清点书目'), ('山石台', '城枫苑', '葵沙巷', '春柳堂')),
    (('理线', '更换标牌'), ('青鹭门', '川铃塔', '花雨廊', '浮云屋')),
)


def unseen_cases():
    for index, (roles, (first, kept, second, next_place)) in enumerate(SCENES):
        for a, b, old, new in ((*roles, first, second), (*roles[::-1], second, first)):
            revision = (f'{new}划给{a}当新地点，{old}的安排作废。{b}的地点照常。' if index % 2
                        else f'{a}原定在{old}做，刚确定改用{new}，{b}的地点不用跟着改。')
            yield (a, b), (
                turn('initial', f'记下两处：{a}在{old}处理，{b}在{kept}做。', **{a: old, b: kept}),
                transition('single', revision, {a: new}, {a: old}),
                turn('proposal', f'要不要让{b}去{next_place}？这个先讨论。'),
                turn('withdrawal', f'不采纳{b}去{next_place}的提议，仍用{kept}。'),
                turn('query', f'按现在的安排，{a}和{b}各在哪？'),
                turn('topic', '另外问一句，木桌沾水怎么擦？'),
                transition('both', f'重新确定两处地点：{a}由{new}改到{next_place}；{b}由{kept}改到{old}。',
                           {a: next_place, b: old}, {a: new, b: kept}),
                turn('ambiguous', f'还是改去{kept}吧，暂时没说是哪项。'),
            )


@torch.inference_mode()
def inspect(writer, tokenizer, source, data, margin, device):
    chars, features, expected, starts, ends, allowed = data
    logits = torch.cat([span_logits(writer, chars[i:i + 16], features[i:i + 16], allowed[i:i + 16], device).cpu()
                        for i in range(0, len(chars), 16)])
    relative = logits[:, 1:] - logits[:, :1]
    top_scores, top_ids = relative.topk(16)
    rows = []
    for i, (text, role, gold, owners) in enumerate(source):
        limit = expected[i].item()
        correct = relative[i, limit - 1] if limit else None
        rank = int((relative[i] > correct).sum()) + 1 if correct is not None else None
        baseline = relative[i].argmax().item()
        prediction = text[starts[baseline]:ends[baseline] + 1]
        best = float(relative[i, baseline])
        options = {}
        for value, j in zip(top_scores[i].tolist(), top_ids[i].tolist(), strict=True):
            if value < margin:
                continue
            span = text[starts[j]:ends[j] + 1]
            ids = tokens(tokenizer, span)
            if span not in options and 1 <= len(ids) <= 4 and not set(ids) & set(tokenizer.all_special_ids):
                options[span] = value
        rows.append({'role': role, 'expected': gold, 'best': prediction, 'best_margin': best if best > -torch.inf else None,
                     'correct_rank': rank, 'correct_margin': float(correct) if correct is not None else None,
                     'options': list(options.items())})
    return rows


def packed(rows):
    return ([(r['best'], r['best_margin'] if r['best_margin'] is not None else -torch.inf, r['expected']) for r in rows],
            [r['options'] for r in rows])


def calibrate_on_state(sequences, events, rows, cutoff):
    def simulate(penalty):
        requested, ranked = iter(events), iter(rows)
        tally = Counter()
        for roles, turns in sequences:
            state = {}
            for event in turns:
                needed = next(requested)
                prediction = {role: next(ranked) for role in roles}
                eligible = {}
                for role in needed:
                    options = rank_role_spans(prediction[role]['options'], event['text'], state.get(role), penalty=penalty)
                    if options and options[0][1] >= cutoff:
                        eligible[role] = options[0][0]
                changes = complete_role_writes(needed, eligible)
                state.update(changes)
                tally['exact'] += changes == event['expected']
                tally['retired'] += sum(event.get('retired', {}).get(role) == value for role, value in changes.items())
                tally['false'] += len(changes.keys() - event['expected'].keys())
        return dict(tally)

    scores = {p: simulate(p) for p in (0., .5, 1., 2., 4., 8.)}
    penalty = max(scores, key=lambda p: (scores[p]['exact'], -scores[p]['false'], -scores[p]['retired'], -p))
    return penalty, scores


def diagnostic(sequences, intents, ranked, margin):
    rows, summary = [], Counter()
    event_choices, predictions = iter(intents), iter(ranked)
    for roles, turns in sequences:
        for turn_info in turns:
            authorized = next(event_choices)
            for role in roles:
                row = next(predictions)
                if role not in turn_info['expected']:
                    continue
                correct = row['correct_margin']
                if role not in authorized:
                    issue = 'wrong_intent'
                elif row['correct_rank'] == 1:
                    issue = 'correct_first' if correct >= margin else 'correct_below_no_write'
                elif row['best'] == turn_info.get('retired', {}).get(role):
                    issue = 'old_ranked_first'
                else:
                    issue = 'other_ranked_first'
                summary[f"{turn_info['kind']}:{issue}"] += 1
                rows.append({'kind': turn_info['kind'], 'text': turn_info['text'], 'issue': issue, **row})
    return {'summary': dict(summary), 'rows': rows}


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.set_num_threads(2)
    weights = args.candidate / 'role-transaction.pt'
    reader_path = args.reader / 'head.pt'
    writer_path = SOURCE / 'adapters.pt'
    paths = (Path(__file__), args.checkpoint, weights, args.candidate / 'result.json', reader_path,
             args.reader / 'result.json', args.layer22 / 'attention.pt', args.layer22 / 'comparison.json',
             writer_path, *(MODEL / filename for filename in FILES))
    sources = {str(path): digest(path) for path in paths}
    reference = json.loads((args.candidate / 'result.json').read_text(encoding='utf-8'))
    reader_reference = json.loads((args.reader / 'result.json').read_text(encoding='utf-8'))
    if reference['candidate_sha256'] != sources[str(weights)] or reader_reference['head_sha256'] != sources[str(reader_path)]:
        raise ValueError('Expected the audited writer and reader')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(stage_output_projection=True)
    rotary = model.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, model, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < 2048:
        extend_positions(decoder, rotary, 2048)
    identity = frozen_digest(runtime.organism, runtime.state)
    if any(report['individual_sha256'] != identity for report in (reference, reader_reference)):
        raise ValueError('The source output used a different individual')
    layers = load_recurrent_replacements(decoder, (args.layer22,), sources[str(args.checkpoint)])
    if tuple(layers) != (22,):
        raise ValueError('Expected the same attention layout as the prior run')
    saved = torch.load(weights, weights_only=True, map_location='cpu')
    device = model.device
    writer = CandidateSpanWriter(WIDTH, feature_width=model.config.hidden_size + ROLE_FEATURES, fields=(FIELD,)).to(device)
    writer.load_state_dict(saved['writer'], strict=True)
    intent = RoleUpdateIntent(model.config.hidden_size)
    intent.load_state_dict(saved['intent'], strict=True)
    extractor = FrozenTurnFeatures(decoder, tokenizer)
    groups = {name: list(factory()) for name, factory in (('calibration', fresh_holdout), ('prior', lifecycle_holdout),
                                                         ('unseen', unseen_cases))}
    cutoff = saved['margin']
    predictions, events, diagnostics = {}, {}, {}
    for name, group in groups.items():
        rows = examples(group)
        features = materialize(rows, extractor, restrict=True)
        predictions[name] = inspect(writer.eval(), tokenizer, rows, features, cutoff, device)
        events[name], _ = decisions(intent.eval(), intent_data(group, features))
        diagnostics[name] = diagnostic(group, events[name], predictions[name], cutoff)
    penalty, calibration = calibrate_on_state(groups['calibration'], events['calibration'], predictions['calibration'], cutoff)
    print('calibration', penalty, calibration, flush=True)
    roles = tuple(sorted({role for group in groups.values() for pair, _ in group for role in pair}))
    read_weights = torch.load(reader_path, weights_only=True, map_location='cpu')['weights']
    reader = make_head(model, tokenizer, read_weights['scaffold_tokens'], roles)
    reader.load_state_dict(read_weights, strict=True)
    reader.to(device).eval().requires_grad_(False)
    settings = torch.load(writer_path, weights_only=True, map_location='cpu')
    torch.cuda.empty_cache()
    model.lm_head.to(device)
    reports = {}
    with using(layers, 'recurrent'), torch.inference_mode():
        memory = records(runtime.organism, HELD)
        before = read_persistent(decoder, tokenizer, runtime.organism, memory)
        for name in ('prior', 'unseen'):
            baseline, options = packed(predictions[name])
            kwargs = {'events': events[name], 'answer_kinds': ('single', 'query', 'both')}
            arguments = (decoder, tokenizer, cutoff, groups[name], baseline, reader_path, reader, roles, settings)
            reports[name] = {'baseline': replay(*arguments, **kwargs),
                             'reranked': replay(*arguments, **kwargs, shortlists=options,
                                                select_spans=partial(rank_role_spans, penalty=penalty))}
            print(name, diagnostics[name]['summary'], {k: v['summary'] for k, v in reports[name].items()}, flush=True)
        after = read_persistent(decoder, tokenizer, runtime.organism, memory)
    if (identity != frozen_digest(runtime.organism, runtime.state)
            or any(digest(Path(path)) != value for path, value in sources.items())):
        raise ValueError('A protected input changed during evaluation')
    store_json(args.output / 'result.json', {'arms': reports, 'diagnostics': diagnostics, 'penalty': penalty,
               'calibration': calibration, 'dropped_span_checks': check_incomplete(reports['unseen']['reranked']),
               'persistent_unchanged': before == after, 'persistent': after, 'sources': sources,
               'individual_sha256': identity, 'seconds': perf_counter() - started})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'layer22', 'reader', 'candidate', 'output'):
        cli.add_argument(name, type=Path)
    main(cli.parse_args())
