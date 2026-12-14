"""Scope retired-span evidence to competing writes and inspect every memory row."""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
from time import perf_counter

from torch.nn import functional as F

from scripts.audit_spora_relation_updates import (
    DEV, FILES, MODEL, AutoTokenizer, FrozenTurnFeatures, RelationBinding, RelationTurnGate,
    decode_value, digest, evidence_features, extend_positions, frozen_digest, load_full_streamed,
    load_integrated_runtime, load_recurrent_replacements, replay, route_features, store_json, torch, using,
)
from scripts.audit_spora_revision_span_evidence import (
    CHALLENGE, RETIRED, WRITE, SpanCommitment, contrast_sessions, pair_features, verified_weights,
)
from scripts.audit_spora_stateful_revision import annotated, fresh

JOINT = (
    ('灰梅班', '青塔班', '光藤篮', '黑釉坛', '179436', '850241'),
    ('山漆队', '滩松队', '扁云盘', '青埂罐', '365612', '435019'),
    ('长井组', '细桥组', '砂纹夹', '银蒲盒', '839571', '479503'),
    ('麦流组', '木溪组', '亮锡盒', '远灰罐', '125097', '748691'),
)
JOINT_PHRASES = {
    'calibration': (
        '定下使用关系：{a}领{p}，{b}领{q}。',
        '请登记{p}为{x}，{q}为{y}。',
        '{p}启用{u}号，旧签{x}扔掉；{q}将{y}注销，换号{v}。',
        '{p}保留{u}号。只给{q}重贴{w}号，撤下{v}号。',
        '把建议「{p}改成{h}、{q}改成{k}」记为未审批，继续照旧。',
        '{q}保留{w}号；把{p}的{u}号注销，启用{h}号。',
    ),
    'joint': (
        '这批按最终安排分发，{a}签领{p}，{b}签领{q}。',
        '在标签册录定，{p}配{x}号，{q}配{y}号。',
        '给{p}留作准的是{u}号，以前的{x}撤下；{q}先撕掉{y}，正式贴{v}号。',
        '确认仍按{u}号识别{p}；现在把{q}的{v}废掉，以{w}作为正式编号。',
        '念一下讨论稿「给{p}印{h}号，给{q}印{k}号」。别按讨论稿换签。',
        '给{p}核发{h}号，把它现有的{u}号封存；{q}还是按{w}号识别。',
    ),
}


def joint_sessions(split, records):
    base = 510000 if split == 'calibration' else 560000
    for index, row in enumerate(records):
        for reverse in (False, True):
            a, b, p, q, x, y = row
            if reverse:
                a, b, p, q, x, y = b, a, q, p, y, x
            u, v, w, h, k = (str(base + 100 * index + 10 * reverse + i) for i in (1, 3, 4, 5, 7))
            texts = (phrase.format(a=a, b=b, p=p, q=q, x=x, y=y, u=u, v=v, w=w, h=h, k=k)
                     for phrase in JOINT_PHRASES[split])
            turns = (
                (1, {a: p, b: q}, 'initial'), (2, {p: x, q: y}, 'initial'),
                (2, {p: u, q: v}, 'dual_revision'), (2, {q: w}, 'mixed'),
                (0, {}, 'quotation'), (2, {p: h}, 'mixed'),
            )
            yield {'topics': (a, b), 'objects': (p, q), 'turns': [
                dict(text=text, type=typ, update=change, condition=condition)
                for text, (typ, change, condition) in zip(texts, turns, strict=True)
            ]}


def scope_choices(baseline, probabilities, threshold, *, veto=False):
    """Challenge an existing choice only when its span looks explicitly retired."""
    if baseline.shape[-1] < 2:
        return baseline
    chosen = baseline.argmax(dim=-1, keepdim=True)
    role = probabilities.argmax(dim=-1)
    retired = (role == RETIRED) & (probabilities[..., RETIRED] >= threshold)
    challenge = retired.gather(-1, chosen)
    supported = (role == WRITE) & (probabilities[..., WRITE] >= threshold)
    alternatives = probabilities[..., WRITE].masked_fill(~supported, -torch.inf)
    choose = challenge if veto else challenge & supported.any(dim=-1, keepdim=True)
    return torch.where(choose, alternatives, baseline)


def bank_records(scene, turn, keys, before, after, gold, codebook, *, tokenizer):
    def snapshot(states):
        records = []
        for index, name in enumerate(('topics', 'objects')):
            bank = states[index]
            if bank is None:
                records.append(dict.fromkeys(scene[name]))
                continue
            read = bank.read(keys[index])
            result = {}
            for subject, vector in zip(scene[name], read, strict=True):
                value = None
                if vector.norm() >= 0.1:
                    if index == 0:
                        similarity, candidate = (keys[1] @ F.normalize(vector, dim=-1)).max(dim=0)
                        if similarity >= .995:
                            value = scene['objects'][int(candidate)]
                    else:
                        value = decode_value(vector, 6, codebook, tokenizer)
                result[subject] = value
            records.append(result)
        return records

    prior, found = snapshot(before), snapshot(after)
    expected = [{name: records.get(name) for name in observed}
                for records, observed in zip(gold, found, strict=True)]
    differences = [
        [name for name, value in new.items()
         if value != old[name] and (turn['type'] != i or name not in turn['update'])]
        for i, (old, new) in enumerate(zip(prior, found, strict=True), start=1)
    ]
    return {'expected': expected, 'found': found, 'unexpected_changes': differences}


def summarize(cases, replay_result):
    conditions = {}
    for case, rows in zip(cases, replay_result['rows'], strict=True):
        for turn, detail in zip(case['turns'], rows['turns'], strict=True):
            condition = turn.get('condition', 'revision' if len(turn['update']) == 1
                                 else 'initial' if turn['type'] else 'keep')
            totals = conditions.setdefault(condition, Counter())
            written = detail['written']
            bank = detail['banks']
            changes = bank['unexpected_changes']
            totals['total'] += 1
            totals['writes_exact'] += written == turn['update']
            totals['expected_targets_correct'] += sum(written.get(key) == value for key, value in turn['update'].items())
            totals['expected_targets'] += len(turn['update'])
            totals['unexpected_changes'] += sum(map(len, changes))
            totals['full_banks_exact'] += bank['expected'] == bank['found']
            totals['retired_written'] += sum(written.get(key) == value for key, value in turn.get('retired', {}).items())
            totals['missed_targets'] += sum(key not in written for key in turn['update'])
    replay_result['conditions'] = conditions
    replay_result['summary']['full_banks_exact'] = sum(c['full_banks_exact'] for c in conditions.values())
    replay_result['summary']['unexpected_changes'] = sum(c['unexpected_changes'] for c in conditions.values())
    return replay_result


def baseline_matches(actual, previous):
    for current, old in zip(actual['rows'], previous['rows'], strict=True):
        for row, old_row in zip(current['turns'], old['turns'], strict=True):
            if {key: value for key, value in row.items() if key != 'banks'} != old_row:
                raise ValueError('Control replay changed')


def load_frozen_study(checkpoint, layer22, sources, packs):
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(checkpoint, base, MODEL, disposable_base=True)
    model = runtime.decoder.eval().requires_grad_(False)
    if model.position_table_max_position < 2048:
        extend_positions(model, rotary, 2048)
    identity = frozen_digest(runtime.organism, runtime.state)
    if any(identity != pack['individual_sha256'] for pack in packs):
        raise ValueError('Frozen individual mismatch')
    layers = load_recurrent_replacements(model, (layer22,), sources[checkpoint])
    if tuple(layers) != (22,):
        raise ValueError('Expected layer 22')
    return tokenizer, base, model, runtime, identity, layers


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    begun = perf_counter()
    torch.set_num_threads(2)
    base_paths = (args.checkpoint, args.layer22 / 'attention.pt', *(MODEL / name for name in FILES))
    paths = (*base_paths, args.layer22 / 'comparison.json', Path(__file__),
             Path('scripts/audit_spora_relation_updates.py'), Path('scripts/audit_spora_revision_span_evidence.py'),
             Path('scripts/audit_spora_stateful_revision.py'), Path('spora/research_relation_updates.py'),
             Path('spora/research_relation_chain.py'), args.update / 'gate.pt', args.update / 'result.json',
             args.span / 'span-evidence.pt', args.span / 'result.json')
    sources = {path: digest(path) for path in paths}
    gate_pack = verified_weights(args.update, 'gate.pt', sources)
    span_pack = verified_weights(args.span, 'span-evidence.pt', sources)
    for pack in (gate_pack, span_pack):
        prior = {Path(path).resolve(): expected for path, expected in pack['sources'].items()}
        mandatory = (*base_paths, args.update / 'gate.pt') if pack is span_pack else base_paths
        if any(prior.get(path.resolve()) != sources[path] for path in mandatory):
            raise ValueError('Frozen policy input mismatch')

    tokenizer, base, model, runtime, identity, layers = load_frozen_study(
        args.checkpoint, args.layer22, sources, (gate_pack, span_pack)
    )
    width = base.config.hidden_size
    gate = RelationTurnGate(width).eval().requires_grad_(False)
    writer = RelationBinding(width).eval().requires_grad_(False)
    head = SpanCommitment(width).eval().requires_grad_(False)
    gate.load_state_dict(gate_pack['weights'], strict=True)
    writer.load_state_dict(gate_pack['candidate_writer'], strict=True)
    head.load_state_dict(span_pack['weights'], strict=True)

    calibration = [*annotated('calibration'), *contrast_sessions('calibration', DEV),
                   *joint_sessions('calibration', DEV)]
    groups = {'calibration': calibration, 'held': list(annotated('held')), 'fresh': list(fresh()),
              'challenge': list(contrast_sessions('challenge', CHALLENGE)), 'joint': list(joint_sessions('joint', JOINT))}
    entities = [{name for case in cases for kind in ('topics', 'objects') for name in case[kind]} for cases in groups.values()]
    if any(a & b for i, a in enumerate(entities) for b in entities[i + 1:]):
        raise ValueError('Shared entities across evaluation partitions')
    extractor = FrozenTurnFeatures(model, tokenizer, depth=23, single_sequence=True)
    with using(layers, 'recurrent'):
        cache = {name: evidence_features(extractor, cases) for name, cases in groups.items()}
    table = base.get_input_embeddings().weight.detach()[:, ::24].float().cpu().contiguous()
    inspect_banks = partial(bank_records, tokenizer=tokenizer)

    @torch.inference_mode()
    def prepare(group):
        cases, hidden = groups[group], cache[group]
        vector, allowed, gold = route_features(cases, hidden)
        confidence, raw = gate(vector, allowed).softmax(-1).max(-1)
        labels = torch.where(confidence >= gate_pack['cutoff'], raw, 0).tolist()
        probabilities = {}
        baseline = {}

        def select(kind, threshold, text, label, subjects, values, operands, sequence):
            key = text, label, subjects, values
            if key not in baseline:
                baseline[key] = writer(*(value.unsqueeze(0) for value in operands))[0]
            if kind != 'global' and len(values) < 2:
                return baseline[key]
            if key not in probabilities:
                probabilities[key] = head(*pair_features(text, values, operands, sequence)).softmax(-1)
            scores = probabilities[key]
            if kind == 'global':
                eligible = (scores.argmax(-1) == WRITE) & (scores[..., WRITE] >= threshold)
                return scores[..., WRITE].masked_fill(~eligible, -torch.inf)
            return scope_choices(baseline[key], scores, threshold, veto=kind == 'veto')

        @torch.inference_mode()
        def run(kind, threshold=0., *, oracle_route=False):
            policy = None if kind == 'baseline' else partial(select, kind, threshold)
            result = replay(cases, hidden, gold.tolist() if oracle_route else labels, writer, table, tokenizer,
                            span_policy=policy, allow_partial=kind == 'veto',
                            inspect_banks=inspect_banks)
            return summarize(cases, result)
        return run

    def rank(result):
        scores = result['summary']
        false_writes = scores['no_write_turns'] - scores['no_write_exact']
        return scores['write_exact'] - 2 * false_writes, -scores['unexpected_changes'], scores['full_banks_exact']

    dev = prepare('calibration')
    thresholds = (.55, .65, .75, .85, .95)
    scores = {kind: {t: rank(dev(kind, t)) for t in thresholds} for kind in ('redirect', 'veto')}
    chosen = {kind: max(ranks, key=lambda t: (*ranks[t], t)) for kind, ranks in scores.items()}
    print('calibration', rank(dev('baseline')), scores, 'selected', chosen, flush=True)
    legacy = json.loads((args.span / 'result.json').read_text(encoding='utf-8'))['splits']
    results = {}
    for group in ('held', 'fresh', 'challenge', 'joint'):
        run = prepare(group)
        arms = {'baseline': run('baseline'), 'global': run('global', span_pack['cutoff']),
                **{kind: run(kind, t) for kind, t in chosen.items()}}
        if group in legacy:
            baseline_matches(arms['baseline'], legacy[group]['arms']['gate'])
            baseline_matches(arms['global'], legacy[group]['arms']['gate_and_span'])
        if group == 'joint':
            arms.update(oracle_route_baseline=run('baseline', oracle_route=True),
                        oracle_route_redirect=run('redirect', chosen['redirect'], oracle_route=True))
        results[group] = arms
        print(group, {name: arm['summary'] for name, arm in arms.items()}, flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(digest(path) != value for path, value in sources.items()):
        raise ValueError('A frozen input or individual changed')
    store_json(args.output / 'result.json', {'splits': results, 'selected': chosen, 'calibration': scores,
               'baseline_calibration': rank(dev('baseline')), 'sources': {str(p): h for p, h in sources.items()},
               'individual_sha256': identity, 'seconds': perf_counter() - begun,
               'peak_cuda_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('checkpoint', 'layer22', 'update', 'span', 'output'):
        parser.add_argument(argument, type=Path)
    main(parser.parse_args())
