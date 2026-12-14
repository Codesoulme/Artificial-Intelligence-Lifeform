"""Compare joint no-write scores with a conditional span ranker and evidence verification."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from torch.nn import functional as F

from scripts.audit_spora_role_span_ranking import unseen_cases
from scripts.audit_spora_role_state_writer import (
    FIELD, FILES, HELD, MODEL, ROLE_FEATURES, SEED, SOURCE, WIDTH, AutoTokenizer, CandidateSpanWriter,
    FrozenTurnFeatures, atomic_save, calibrate, candidates, digest, examples, extend_positions, frozen_digest,
    load_full_streamed, load_integrated_runtime, load_recurrent_replacements, make_head, materialize, read_persistent,
    records, replay, span_logits, store_json, torch, turn, using,
)
from scripts.audit_spora_role_transactions import (
    EXTRA_SITES, TRAIN_SCENES, boundary_rivals, check_incomplete, decisions, fit_spans, intent_data,
    lifecycle_examples, lifecycle_holdout, retention_examples, rivals, supervision, transition,
)
from spora.research_role_span_evidence import RoleSpanEvidence, verified_role_span
from spora.research_role_transactions import RoleUpdateIntent, complete_role_writes


HELD_ROLES = (
    (('试镜', '签收'), ('柳月馆', '夕桥亭', '秋荷台', '杨杉门')),
    (('校对清样', '装订材料'), ('丹叶楼', '雁沙坡', '芦和坊', '白溪室')),
    (('发票', '安检'), ('棠池庭', '锦坡台', '苇香巷', '黑槐馆')),
    (('装置幕布', '试播音乐'), ('柏灯台', '梅溪厂', '荷川房', '井罗门')),
    (('交卷', '印卷'), ('海池厅', '川明楼', '桃棠亭', '星芦屋')),
    (('组装部件', '测量距离'), ('雾竹楼', '青石路', '莺湖台', '回柳院')),
)


def revision_examples():
    for (roles, (p, q, r), _), s in zip(TRAIN_SCENES, EXTRA_SITES, strict=True):
        for a, b in (roles, roles[::-1]):
            yield (a, b), (
                transition('single', f'{r}划作{a}的新址，原来的{p}失效。{b}在{q}照办。', {a: r}, {a: p}),
                transition('single', f'{a}原先在{p}做，已经明确换用{r}。{b}地点不变。', {a: r}, {a: p}),
                transition('single', f'{a}继续在{r}办，之前传过的{p}已撤下；{b}仍用原点。', {a: r}, {a: p}),
                transition('single', f'{b}还按{q}执行。{s}用作{a}的新场地，早先的{p}不再采用。', {a: s}, {a: p}),
                turn('withdrawal', f'没同意让{a}去{r}；取消这个改口，{b}也不用调。'),
                turn('missing', f'两项得一起调整。{a}新地点是{r}，{b}的地址等通知。'),
                turn('missing', f'要同时更新{a}和{b}，地点还没发过来。'),
                turn('query', f'{a}改去{r}了吗？我只想核对。'),
            )


def held_sequences():
    for index, (roles, (first, kept, second, end)) in enumerate(HELD_ROLES):
        for a, b, old, new in ((*roles, first, second), (*roles[::-1], second, first)):
            edit = (f'{new}用作{a}接下来的场地，先前在{old}的安排取消。{b}那边维持原样。' if index % 2
                    else f'{a}原先用{old}，这次确定换为{new}，{b}还依原计划。')
            yield (a, b), (
                turn('initial', f'开工前记住：{a}这件事在{old}完成，{b}在{kept}完成。', **{a: old, b: kept}),
                transition('single', edit, {a: new}, {a: old}),
                turn('proposal', f'要不考虑让{b}去{end}？这还只是商议。'),
                turn('withdrawal', f'刚说让{b}去{end}的建议撤销，原地点继续用。'),
                turn('query', f'{a}和{b}目前分别在哪？'),
                turn('missing', f'这两项确认都要改。{a}先填{end}，{b}的新地点稍后发来，两项齐了再记。'),
                transition('both', f'地点现在齐了：{a}从{new}调到{end}；{b}由{kept}改去{old}。',
                           {a: end, b: old}, {a: new, b: kept}),
                turn('ambiguous', f'到时改在{kept}，我还没说是哪个动作。'),
            )


@torch.inference_mode()
def top_spans(writer, source, data, device, *, include_gold=False):
    chars, features, targets, starts, ends, allowed = data
    scores = torch.cat([span_logits(writer, chars[i:i + 16], features[i:i + 16], allowed[i:i + 16], device).cpu()
                        for i in range(0, len(chars), 16)])[:, 1:]
    ranked = scores.topk(3 if include_gold else 1).indices
    if include_gold:
        ranked = torch.cat((ranked, (targets - 1).clamp_min(0)[:, None]), dim=1)
    valid = scores.gather(1, ranked).isfinite()
    sample, rank = valid.nonzero(as_tuple=True)
    choice = ranked[sample, rank]
    begin, finish = starts[choice], ends[choice]
    context = features[torch.arange(len(chars)), chars.ne(0).sum(dim=1) - 1]
    x = tuple(tensor.float() for tensor in (features[sample, begin], features[sample, finish], context[sample]))
    y = choice.add(1).eq(targets[sample]).float()
    values = [(i, source[i][0][lo:hi + 1], source[i][2])
              for i, lo, hi in zip(sample.tolist(), begin.tolist(), finish.tolist(), strict=True)]
    return x, y, values


def fit_evidence(verifier, data, device):
    x, targets, _ = data
    rng = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.AdamW(verifier.parameters(), lr=.001)
    weight = (targets.eq(0).sum() / targets.eq(1).sum()).to(device)
    trace = []
    for _ in range(12):
        for ids in torch.randperm(len(targets), generator=rng).split(64):
            result = verifier(*(value[ids].to(device) for value in x))
            loss = F.binary_cross_entropy_with_logits(result, targets[ids].to(device), pos_weight=weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        trace.append(float(loss.detach()))
    return trace


@torch.inference_mode()
def verify_spans(verifier, source, ranked, device):
    x, _, values = ranked
    probabilities = torch.cat([verifier(*(value[i:i + 64].to(device) for value in x)).sigmoid().cpu()
                               for i in range(0, len(values), 64)]).tolist()
    output = [(None, 0., row[2]) for row in source]
    for (index, span, expected), probability in zip(values, probabilities, strict=True):
        output[index] = (span, probability, expected)
    return output


def threshold_for(sequences, events, predictions):
    def score(threshold):
        reads, scope = iter(predictions), iter(events)
        exact, harmful = 0, 0
        for roles, turns in sequences:
            for row in turns:
                proposed = {}
                for role in roles:
                    span, p, _ = next(reads)
                    if (value := verified_role_span(span, p, threshold)) is not None:
                        proposed[role] = value
                changes = complete_role_writes(next(scope), proposed)
                exact += row['expected'] == changes
                harmful += sum(row['expected'].get(role) != written for role, written in changes.items())
        return exact, -harmful, threshold

    return max((.25, .4, .5, .6, .7, .8, .9), key=score)


def admitted(predictions, threshold):
    return [(value or '', 1. if value else -1., expected) for span, p, expected in predictions
            for value in (verified_role_span(span, p, threshold),)]


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    weights = args.candidate / 'role-transaction.pt'
    reader_path = args.reader / 'head.pt'
    settings_path = SOURCE / 'adapters.pt'
    root = Path(__file__).resolve().parents[1]
    paths = (Path(__file__), root / 'spora/research_role_span_evidence.py', root / 'scripts/audit_spora_role_transactions.py',
             root / 'scripts/audit_spora_role_state_writer.py', args.checkpoint, weights, args.candidate / 'result.json',
             reader_path, args.reader / 'result.json', settings_path, args.layer22 / 'attention.pt',
             args.layer22 / 'comparison.json', *(MODEL / name for name in FILES))
    sources = {str(p): digest(p) for p in paths}
    for report, key, path in ((args.candidate / 'result.json', 'candidate_sha256', weights),
                              (args.reader / 'result.json', 'head_sha256', reader_path)):
        if json.loads(report.read_text(encoding='utf-8'))[key] != sources[str(path)]:
            raise ValueError('Expected the audited starting weights')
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
        raise ValueError('Candidate belongs to a different individual')
    layers = load_recurrent_replacements(decoder, (args.layer22,), sources[str(args.checkpoint)])
    if tuple(layers) != (22,):
        raise ValueError('Expected layer 22')
    groups = {'calibration': list(lifecycle_holdout()), 'development': list(unseen_cases()), 'held': list(held_sequences())}
    train = [*supervision(), *retention_examples(), *lifecycle_examples(), *revision_examples()]
    learned = {role for roles, _ in train for role in roles}
    if any(role in learned for group in groups.values() for roles, _ in group for role in roles):
        raise ValueError('An evaluation action name was used during training')
    extractor = FrozenTurnFeatures(decoder, tokenizer)
    training = examples(train)
    materials = materialize(training, extractor, restrict=True)
    old = rivals(train, materials)
    boundaries = boundary_rivals(materials)
    device, width = model.device, model.config.hidden_size + ROLE_FEATURES
    writer = CandidateSpanWriter(WIDTH, feature_width=width, fields=(FIELD,)).to(device)
    intent = RoleUpdateIntent(model.config.hidden_size)
    intent.load_state_dict(saved['intent'], strict=True)
    evaluations, event_counts = {}, {}
    for key, group in groups.items():
        rows = examples(group)
        data = materialize(rows, extractor, restrict=True)
        events, exact = decisions(intent.eval(), intent_data(group, data))
        evaluations[key] = (rows, data, events)
        event_counts[key] = exact
    predictions, traces = {}, {}
    for arm in ('previous', 'joint', 'conditional'):
        writer.load_state_dict(saved['writer'], strict=True)
        if arm != 'previous':
            traces[arm] = fit_spans(writer.train(), materials, old, args.epochs, device, boundaries=boundaries,
                                    conditioned=arm == 'conditional')
        writer.eval()
        if arm == 'conditional':
            verifier = RoleSpanEvidence(width).to(device)
            support = top_spans(writer, training, materials, device, include_gold=True)
            traces['evidence'] = fit_evidence(verifier, support, device)
            del support
            path = args.output / 'conditional.pt'
            atomic_save({'ranker': writer.state_dict(), 'evidence': verifier.state_dict(), 'intent': intent.state_dict(),
                         'sources': sources, 'individual_sha256': identity}, path)
            restored = torch.load(path, weights_only=True, map_location='cpu')
            writer.load_state_dict(restored['ranker'], strict=True)
            verifier.load_state_dict(restored['evidence'], strict=True)
            tested = {k: verify_spans(verifier.eval(), rows, top_spans(writer, rows, data, device), device)
                      for k, (rows, data, _) in evaluations.items()}
            threshold = threshold_for(groups['calibration'], evaluations['calibration'][2], tested['calibration'])
            predictions[arm] = (0., {k: admitted(v, threshold) for k, v in tested.items()})
        else:
            tested = {k: candidates(writer, rows, data, device) for k, (rows, data, _) in evaluations.items()}
            predictions[arm] = (saved['margin'] if arm == 'previous' else calibrate(tested['calibration']), tested)
        print(arm, 'calibrated', predictions[arm][0] if arm != 'conditional' else threshold, flush=True)

    del materials, writer, verifier, restored
    roles = tuple(sorted({role for group in groups.values() for pair, _ in group for role in pair}))
    read_weights = torch.load(reader_path, weights_only=True, map_location='cpu')['weights']
    reader = make_head(model, tokenizer, read_weights['scaffold_tokens'], roles)
    reader.load_state_dict(read_weights, strict=True)
    reader.to(device).eval().requires_grad_(False)
    settings = torch.load(settings_path, weights_only=True, map_location='cpu')
    torch.cuda.empty_cache()
    model.lm_head.to(device)
    reports = {}
    with using(layers, 'recurrent'), torch.inference_mode():
        memory = records(runtime.organism, HELD)
        before = read_persistent(decoder, tokenizer, runtime.organism, memory)
        for group_name in ('held', 'development'):
            report = {}
            for name, (margin, arm) in predictions.items():
                report[name] = replay(decoder, tokenizer, margin, groups[group_name], arm[group_name], reader_path,
                                      reader, roles, settings, events=evaluations[group_name][2],
                                      answer_kinds=('single', 'query', 'both'))
                print(group_name, name, report[name]['summary'], flush=True)
            reports[group_name] = report
        after = read_persistent(decoder, tokenizer, runtime.organism, memory)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(digest(Path(k)) != v for k, v in sources.items()):
        raise ValueError('An experiment input changed during execution')
    store_json(args.output / 'result.json', {'arms': reports, 'event_exact': event_counts, 'threshold': threshold,
               'epochs': args.epochs, 'training_rows': len(training), 'loss': traces, 'sources': sources,
               'individual_sha256': identity, 'weights_sha256': digest(path),
               'dropped_span_checks': check_incomplete(reports['held']['conditional']),
               'persistent_unchanged': before == after, 'persistent': after, 'seconds': perf_counter() - started,
               'peak_cuda_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'layer22', 'reader', 'candidate', 'output'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--epochs', type=int, default=3)
    main(cli.parse_args())
