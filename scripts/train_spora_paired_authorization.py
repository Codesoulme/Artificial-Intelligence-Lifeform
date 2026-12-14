"""Train order-balanced subject authorization and test write-probability policies."""

import argparse
from collections import Counter, defaultdict
from functools import partial
import json
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_relation_updates import (
    DEV, FILES, MODEL, SEED, TRAIN, FrozenTurnFeatures, RelationBinding, RelationTurnGate,
    atomic_save, atoms, digest, evidence_features, frozen_digest, replay, route_features,
    store_json, torch, using,
)
from scripts.audit_spora_revision_span_evidence import CHALLENGE, contrast_sessions, fit, verified_weights
from scripts.audit_spora_scoped_revision import JOINT, bank_records, joint_sessions, load_frozen_study, summarize
from scripts.audit_spora_stateful_revision import annotated, fresh
from scripts.train_spora_subject_authorization import (
    KEEP, NEW_ROSTERS, REGISTER, SubjectAuthorization, add_write_scope, authorization_sessions,
    prove_controls, subject_predictions, subject_rows,
)

PAIRED_HOLDOUT = (
    ('余棠队', '东漆队', '槐纹盏', '银雨匣', '348017', '957361'),
    ('林星班', '檀谷班', '荷竹篮', '长纹盘', '605419', '813567'),
    ('月港组', '桥河组', '石釉桶', '乌苔罐', '324895', '926037'),
    ('风桥队', '南石队', '茅环盒', '田青册', '619502', '751390'),
)
CLAUSES = {
    'train': (
        '正式写入领取安排：{a}用{p}，{b}用{q}。',
        '登记两张标签，{p}的号码为{x}，{q}的号码为{y}。',
        '给{subject}改贴{new}号', '{subject}继续使用标签{old}',
        '现在把{subject}的领取物品改成{object}', '{subject}仍按原领用记录',
        '以下这句只作演练，别更新：{sentence}。',
        '就按这两条办：{sentence}。',
    ),
    'calibration': (
        '把{p}记在{a}下面，{q}登记给{b}。',
        '{p}贴了{x}，{q}贴了{y}，两笔现在入册。',
        '确定{subject}的正式新标是{new}', '维持{subject}的原标识{old}',
        '{subject}的领用对象从现在起定为{object}', '沿用{subject}那边的原安排',
        '把这句加到操作手册当示例「{sentence}」，台账照旧。',
        '今天这份记录确定如下：{sentence}。',
    ),
    'paired': (
        '清册现已签收，{p}由{a}领取，同时把{q}交由{b}保管。',
        '抄录识别号并生效，{p}为{x}号，{q}为{y}号。',
        '{subject}往后按{new}这个号识别', '原来给{subject}挂的{old}号接着有效',
        '为{subject}新指定的领用物是{object}', '照既定手续给{subject}发放就行',
        '请核对这份预案的写法「{sentence}」，当前安排没有批准变更。',
        '负责人的最终答复到了，{sentence}。',
    ),
}


def paired_sessions(split, rosters):
    start = {'train': 640000, 'calibration': 650000, 'paired': 660000}[split]
    separator = {'train': '；', 'calibration': '，另外', 'paired': '。另有一项，'}[split]
    register, tags, edit_number, keep_number, edit_object, keep_object, quote, approve = CLAUSES[split]
    for scene_id, (a, b, p, q, x, y) in enumerate(rosters):
        register_text = register.format(a=a, b=b, p=p, q=q)
        tags_text = tags.format(p=p, q=q, x=x, y=y)
        for target_side in (0, 1):
            owner, other = ((a, b) if target_side == 0 else (b, a))
            asset, untouched = ((p, q) if target_side == 0 else (q, p))
            old = y if target_side == 0 else x
            new = str(start + scene_id * 100 + 4 + target_side)
            code_edit = edit_number.format(subject=asset, new=new)
            code_keep = keep_number.format(subject=untouched, old=old)
            object_edit = edit_object.format(subject=owner, object=untouched)
            object_keep = keep_object.format(subject=other)
            for keep_first in (False, True):
                def join(first, second):
                    return separator.join((second, first) if keep_first else (first, second))

                number = join(code_edit, code_keep)
                object_turn = join(object_edit, object_keep)
                conditions = (
                    (register_text, 1, {a:p, b:q}, 'initial'),
                    (tags_text, 2, {p:x, q:y}, 'initial'),
                    (approve.format(sentence=number), 2, {asset:new}, 'paired_number'),
                    (quote.format(sentence=number), 0, {}, 'paired_quote'),
                    (approve.format(sentence=object_turn), 1, {owner:untouched}, 'paired_assignment'),
                )
                yield {'topics': (a, b), 'objects': (p, q), 'pair': [scene_id, target_side, keep_first],
                       'turns': [dict(text=text, type=typ, update=update, condition=condition)
                                 for text, typ, update, condition in conditions]}


def predict_mask(kind, probabilities, threshold):
    if kind == 'prior':
        return subject_predictions(probabilities, threshold).ne(KEEP)
    if kind == 'multi_only' and len(probabilities) == 1:
        return torch.ones(len(probabilities), dtype=torch.bool)
    return probabilities[:, REGISTER:].sum(-1) >= threshold


def selected_routes(gate, cutoff, cases, hidden):
    vector, allowed, _ = route_features(cases, hidden)
    confidence, labels = gate(vector, allowed).softmax(-1).max(-1)
    return torch.where(confidence >= cutoff, labels, 0).tolist()


def measure_calibration(cases, routes, results, predictions):
    false_writes = missed = initial_missed = 0
    for case in cases:
        for turn in case['turns']:
            relation = next(routes)
            if relation == 0:
                continue
            subjects, _ = atoms(turn['text'], case)[relation - 1]
            entry = turn['text'], relation, subjects
            selected = predictions[entry]
            expected = results[entry][-1]
            false_writes += int((selected & expected.eq(KEEP)).sum())
            missed += int((~selected & expected.ne(KEEP)).sum())
            initial_missed += int((~selected & expected.eq(REGISTER)).sum())
    return {'false_writes': false_writes, 'missed': missed, 'initial_missed': initial_missed}


def paired_scores(cases, arm):
    by_pair = defaultdict(Counter)
    by_order = defaultdict(Counter)
    for case, result in zip(cases, arm['rows'], strict=True):
        group, role, keep_first = case['pair']
        for turn, record in zip(case['turns'], result['turns'], strict=True):
            condition = turn['condition']
            if condition.startswith('paired_'):
                ok = record['written'] == turn['update']
                by_pair[group, condition]['turns'] += 1
                by_pair[group, condition]['exact'] += ok
                grade = by_order[condition, 'keep_first' if keep_first else 'change_first']
                grade['exact'] += ok
                grade['turns'] += 1
    return {'all_four': {name: sum(c['exact'] == 4 for (i, kind), c in by_pair.items() if kind == name)
                         for name in ('paired_number', 'paired_quote', 'paired_assignment')},
            'per_order': {f'{kind}/{order}': value for (kind, order), value in by_order.items()}}


def study_groups():
    groups = {
        'train': [*annotated('train'), *authorization_sessions('train', TRAIN), *paired_sessions('train', TRAIN)],
        'calibration': [*annotated('calibration'), *authorization_sessions('calibration', DEV),
                        *contrast_sessions('calibration', DEV), *paired_sessions('calibration', DEV)],
        'held': list(annotated('held')), 'fresh': list(fresh()),
        'challenge': list(contrast_sessions('challenge', CHALLENGE)),
        'joint': list(joint_sessions('joint', JOINT)), 'new': list(authorization_sessions('new', NEW_ROSTERS)),
        'paired': list(paired_sessions('paired', PAIRED_HOLDOUT)),
    }
    entities = [{term for case in cases for field in ('topics', 'objects') for term in case[field]}
                for cases in groups.values()]
    if any(a & b for i, a in enumerate(entities) for b in entities[i + 1:]):
        raise ValueError('Overlapping split entities')
    return groups


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    begun = perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    source_code = (Path(__file__), Path('scripts/audit_spora_scoped_revision.py'),
                   Path('scripts/audit_spora_relation_updates.py'), Path('scripts/train_spora_subject_authorization.py'),
                   Path('scripts/audit_spora_revision_span_evidence.py'), Path('scripts/audit_spora_stateful_revision.py'),
                   Path('spora/research_relation_updates.py'), Path('spora/research_relation_chain.py'))
    base_paths = (args.checkpoint, args.layer22 / 'attention.pt', *(MODEL / name for name in FILES))
    paths = (*base_paths, args.layer22 / 'comparison.json', *source_code, args.update / 'gate.pt',
             args.update / 'result.json', args.auth / 'subject-authorization.pt', args.auth / 'result.json')
    sources = {path: digest(path) for path in paths}
    gate_pack = verified_weights(args.update, 'gate.pt', sources)
    old_pack = verified_weights(args.auth, 'subject-authorization.pt', sources)
    for pack in (gate_pack, old_pack):
        prior = {Path(file).resolve(): sha for file, sha in pack['sources'].items()}
        required = (*base_paths, args.update / 'gate.pt') if pack is old_pack else base_paths
        if any(prior.get(p.resolve()) != sources[p] for p in required):
            raise ValueError('Frozen policy inputs mismatch')
    tokenizer, base, model, runtime, identity, layers = load_frozen_study(
        args.checkpoint, args.layer22, sources, (gate_pack, old_pack)
    )
    width = base.config.hidden_size
    gate = RelationTurnGate(width)
    writer = RelationBinding(width)
    old_head = SubjectAuthorization(width)
    head = SubjectAuthorization(width)
    for module, weights in ((gate, gate_pack['weights']), (writer, gate_pack['candidate_writer']),
                            (old_head, old_pack['weights'])):
        module.load_state_dict(weights, strict=True)
        module.eval().requires_grad_(False)

    groups = study_groups()
    extractor = FrozenTurnFeatures(model, tokenizer, depth=23, single_sequence=True)
    with using(layers, 'recurrent'):
        hidden = {group: evidence_features(extractor, cases) for group, cases in groups.items()}
    print('features', {name: len(cache) for name, cache in hidden.items()}, flush=True)
    train = subject_rows(groups['train'], hidden['train'])
    inputs = tuple(torch.cat(column) for column in zip(*train.values(), strict=True))
    trace = fit(head, inputs)
    head.eval().requires_grad_(False)

    @torch.inference_mode()
    def predict(network, rows):
        return {key: network(*features).softmax(-1) for key, (*features, _) in rows.items()}

    dev_rows = subject_rows(groups['calibration'], hidden['calibration'])
    dev_probs = predict(head, dev_rows)
    with torch.inference_mode():
        dev_routes = selected_routes(gate, gate_pack['cutoff'], groups['calibration'], hidden['calibration'])
    kinds = ('all_rows', 'multi_only')
    calibration = {kind: {} for kind in kinds}
    for kind in kinds:
        for threshold in (.35, .45, .55, .65, .75, .85, .95):
            masks = {entry: predict_mask(kind, probs, threshold) for entry, probs in dev_probs.items()}
            calibration[kind][threshold] = measure_calibration(groups['calibration'], iter(dev_routes), dev_rows, masks)

    def rank(scores):
        return -scores['initial_missed'], -2 * scores['false_writes'] - scores['missed'], -scores['false_writes']

    chosen = {kind: max(calibration[kind], key=lambda t: (*rank(calibration[kind][t]), t)) for kind in kinds}
    weights = args.output / 'subject-authorization-balanced.pt'
    atomic_save({'weights': head.state_dict(), 'cutoffs': chosen,
                 'individual_sha256': identity, 'sources': {str(p): sha for p, sha in sources.items()}}, weights)
    head.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True)['weights'], strict=True)
    print('selected', chosen, {kind: calibration[kind][t] for kind, t in chosen.items()}, flush=True)

    previous = json.loads((args.auth / 'result.json').read_text(encoding='utf-8'))['splits']
    table = base.get_input_embeddings().weight.detach()[:, ::24].float().cpu().contiguous()
    inspect = partial(bank_records, tokenizer=tokenizer)
    results = {}
    with torch.inference_mode():
        for group in ('held', 'fresh', 'challenge', 'joint', 'new', 'paired'):
            cases, cache = groups[group], hidden[group]
            rows = subject_rows(cases, cache)
            routes = selected_routes(gate, gate_pack['cutoff'], cases, cache)
            current_probs = predict(head, rows)
            old_probs = predict(old_head, rows)

            masks = {'prior': {entry: predict_mask('prior', probs, old_pack['cutoff']) for entry, probs in old_probs.items()},
                     **{kind: {entry: predict_mask(kind, probs, chosen[kind]) for entry, probs in current_probs.items()}
                        for kind in kinds},
                     'oracle': {entry: row[-1].ne(KEEP) for entry, row in rows.items()}}

            def pick(decisions, text, relation, subjects, values, operands, hidden):
                admitted = decisions[text, relation, subjects]
                scores = writer(*(x.unsqueeze(0) for x in operands))[0]
                return scores.masked_fill(~admitted.unsqueeze(-1), -torch.inf)

            arms = {}
            for name in ('baseline', 'prior', *kinds, 'oracle'):
                policy = None if name == 'baseline' else partial(pick, masks[name])
                arm = replay(cases, cache, routes, writer, table, tokenizer, span_policy=policy,
                             allow_partial=policy is not None, inspect_banks=inspect)
                arms[name] = add_write_scope(cases, summarize(cases, arm))
                if group == 'paired':
                    arms[name]['paired'] = paired_scores(cases, arms[name])
            if group in previous:
                prove_controls(arms['baseline'], previous[group]['arms']['baseline'])
                prove_controls(arms['prior'], previous[group]['arms']['learned_subjects'])
            results[group] = arms
            print(group, {name: arm['summary'] for name, arm in arms.items()}, flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(digest(p) != h for p, h in sources.items()):
        raise ValueError('A frozen source or individual changed during the run')
    store_json(args.output / 'result.json', {'splits': results, 'cutoffs': chosen, 'calibration': calibration,
               'trace': trace, 'training_counts': inputs[-1].bincount(minlength=3).tolist(),
               'sources': {str(p): h for p, h in sources.items()}, 'individual_sha256': identity,
               'weights_sha256': digest(weights), 'seconds': perf_counter() - begun,
               'peak_cuda_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'layer22', 'update', 'auth', 'output'):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
