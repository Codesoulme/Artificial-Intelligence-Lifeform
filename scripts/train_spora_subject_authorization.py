"""Train per-subject write authorization and replay the two relation memories."""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
import re
from time import perf_counter

from torch import nn
from torch.nn import functional as F

from scripts.audit_spora_relation_updates import (
    DEV, FILES, MODEL, SEED, TRAIN, FrozenTurnFeatures, RelationBinding, RelationTurnGate,
    atomic_save, atoms, digest, evidence_features, frozen_digest, replay, route_features, span,
    store_json, torch, using,
)
from scripts.audit_spora_revision_span_evidence import CHALLENGE, contrast_sessions, fit, verified_weights
from scripts.audit_spora_scoped_revision import (
    JOINT, bank_records, joint_sessions, load_frozen_study, summarize,
)
from scripts.audit_spora_stateful_revision import annotated, fresh

KEEP, REGISTER, REPLACE = range(3)
NEW_ROSTERS = (
    ('灯港队', '金湖队', '米釉壶', '日白筐', '961275', '457139'),
    ('沙湾班', '空竹班', '灰瓷袋', '墨角册', '627581', '852165'),
    ('林泥组', '松埂组', '环灰桶', '泥槐匣', '153072', '930615'),
    ('黄纸队', '新亭队', '黄榆盘', '纹杉罐', '825041', '954132'),
)
PHRASES = {
    'train': (
        '办理领用，{a}用{p}，{b}用{q}。',
        '登记两个贴签：{p}用{x}；{q}用{y}。',
        '保留{p}的{x}号，{q}从{y}号替换为{u}号。',
        '{p}启用新号{v}，{q}确认维持原来那条。',
        '旧标签先撤掉，给{q}打印{w}，给{p}打印{h}。',
        '这句仅用来举例：「{p}改成{k}，{q}改成{m}」，严禁写入。',
        '用新的{m}给{q}贴签；至于{p}，{h}照旧。',
        '{a}之后跟{q}交接；{b}的安排保持。',
        '{b}切换到{p}，目前{a}的安排无需变动。',
        '两边调换回来，{a}恢复用{p}，{b}改为{q}。',
        '{a}继续原安排，传闻有人会让{b}改用{p}，还没决定。',
        '给{p}重新贴上{k}号。另一个{q}一直用{m}，保持不动。',
        '{q}从现在起认{u}号；{p}仍是{k}号，无须修改。',
    ),
    'calibration': (
        '清单生效，{p}分给{a}，{q}分给{b}。',
        '确认{p}的标志是{x}，{q}的标志是{y}，请录入。',
        '{p}的{x}不要动；一项变更：去掉{q}原签{y}，重新写成{u}。',
        '与{q}有关的条目沿用，另一条{p}请修订为{v}。',
        '{h}正式成为{p}的码，{w}正式成为{q}的码，两个立即改。',
        '未定稿内写「{p}换成{k}，{q}用{m}」，等确认再改。',
        '{p}的{h}继续有效，至于{q}，现在只有{m}有效。',
        '维持{b}这一边。{q}划给{a}作新安排。',
        '批准{b}领用{p}，{a}的记录按原先维持。',
        '把领用重新分开：安排{b}用{q}；恢复{a}领{p}。',
        '请转述「建议把{p}交给{b}」，{a}继续照旧，两条均不更新。',
        '{q}不改；{p}的标签记为{k}并生效。',
        '现核发{u}号给{q}，{p}原来的{k}这次保留。',
    ),
    'new': (
        '交接表最终照此办理，给{a}领{p}，另给{b}领{q}。',
        '签字入册，{p}的识别号为{x}，{q}的为{y}。',
        '现定{u}标到{q}，原标{y}落档；{p}的{x}照常辨认。',
        '这次动的是{p}，新标{v}拿去使用。{q}那边之前的就行。',
        '最终编号改为{p}的{h}和{q}的{w}，两项贴新的。',
        '「{p}贴{k}和{q}贴{m}」是模拟操作的台词，台账照原整数。',
        '正式使用新的{m}编号识别{q}，另外{p}的{h}仍有效。',
        '原样交接{b}的那件物品，把新的{q}划归{a}即可。',
        '{a}在册安排照常执行；{b}这边的交接物品换为{p}。',
        '正式恢复每组原来的领用，{a}回到{p}，{b}回到{q}。',
        '「再分给{b}一个{p}」只是咱们在模拟，{a}仍按已有手续执行。',
        '唯独{p}换标：新刻{k}立即生效；{q}还按{m}识别。',
        '照原样留存{p}的{k}，给{q}新制{u}，这次只变后一项。',
    ),
}


def authorization_sessions(split, records):
    base = {'train': 610000, 'calibration': 620000, 'new': 630000}[split]
    for index, record in enumerate(records):
        for reverse in (False, True):
            a, b, p, q, x, y = record
            if reverse:
                a, b, p, q, x, y = b, a, q, p, y, x
            u, v, w, h, k, m = (str(base + 100 * index + 10 * reverse + i) for i in range(1, 7))
            text = [pattern.format(a=a, b=b, p=p, q=q, x=x, y=y, u=u, v=v, w=w, h=h, k=k, m=m)
                    for pattern in PHRASES[split]]
            targets = (
                (1, {a:p, b:q}, REGISTER, 'initial'), (2, {p:x, q:y}, REGISTER, 'initial'),
                (2, {q:u}, REPLACE, 'mixed'), (2, {p:v}, REPLACE, 'mixed'),
                (2, {p:h, q:w}, REPLACE, 'dual_revision'), (0, {}, KEEP, 'quotation'),
                (2, {q:m}, REPLACE, 'mixed'), (1, {a:q}, REPLACE, 'mixed_object'),
                (1, {b:p}, REPLACE, 'mixed_object'), (1, {a:p, b:q}, REPLACE, 'dual_object'),
                (0, {}, KEEP, 'quotation'), (2, {p:k}, REPLACE, 'mixed'), (2, {q:u}, REPLACE, 'mixed'),
            )
            yield {'topics': (a, b), 'objects': (p, q), 'turns': [
                dict(text=line, type=kind, update=changes, mode=mode, condition=condition)
                for line, (kind, changes, mode, condition) in zip(text, targets, strict=True)
            ]}


class SubjectAuthorization(nn.Module):
    """Predict one operation for each mentioned subject within the proposed relation."""

    def __init__(self, width, projection=48):
        super().__init__()
        self.projections = nn.ModuleList(nn.Linear(width, projection) for _ in range(4))
        self.classifier = nn.Sequential(nn.Linear(4 * projection + 2, 64), nn.GELU(), nn.Linear(64, 3))

    def forward(self, subject, clause, local_end, final, relation):
        sources = (subject, clause, local_end, final)
        features = [layer(F.layer_norm(x.float(), x.shape[-1:]))
                    for layer, x in zip(self.projections, sources, strict=True)]
        return self.classifier(torch.cat((*features, relation.float()), dim=-1))


def subject_inputs(text, subjects, relation, sequence):
    weak = [-1, *(m.start() for m in re.finditer(r'[，；。！？、]', text)), len(text)]
    strong = [*(m.start() for m in re.finditer(r'[；。！？]', text)), len(text)]
    offsets = [span(text, subject) for subject in subjects]
    rows = []
    for begin, end in offsets:
        start = max(boundary for boundary in weak if boundary < begin) + 1
        stop = min(boundary for boundary in weak if boundary >= end)
        region_end = min(boundary for boundary in strong if boundary >= end)
        following = [left for left, _ in offsets if left >= end]
        if following and min(following) < region_end:
            between = [boundary for boundary in weak if end <= boundary < min(following)]
            region_end = max(between) if between else min(following) - 1
        rows.append((sequence[begin:end].mean(0), sequence[start:stop].mean(0),
                     sequence[min(region_end, len(text)-1)], sequence[-1],
                     sequence.new_tensor((relation == 1, relation == 2))))
    return tuple(torch.stack(column) for column in zip(*rows, strict=True))


def subject_rows(cases, hidden):
    rows = {}
    for case in cases:
        previous = [set(), set()]
        for turn in case['turns']:
            text = turn['text']
            for relation, (subjects, values) in enumerate(atoms(text, case), start=1):
                if not subjects or not values:
                    continue
                features = subject_inputs(text, subjects, relation, hidden[text])
                modes = torch.tensor([
                    (REPLACE if subject in previous[relation - 1] else REGISTER) if
                    turn['type'] == relation and subject in turn['update'] else KEEP
                    for subject in subjects
                ])
                key = text, relation, subjects
                if key in rows and not torch.equal(rows[key][-1], modes):
                    raise ValueError('One isolated sentence has inconsistent target supervision')
                rows[key] = (*features, modes)
            if turn['type']:
                previous[turn['type'] - 1].update(turn['update'])
    return rows


def subject_predictions(probabilities, threshold):
    scores, modes = probabilities.max(dim=-1)
    return torch.where(scores >= threshold, modes, KEEP)


def authorization_rank(predictions, expected):
    authorize = predictions.ne(KEEP)
    required = expected.ne(KEEP)
    unauthorized = int((authorize & ~required).sum())
    missed = int((~authorize & required).sum())
    return -2 * unauthorized - missed, -unauthorized, int(predictions.eq(expected).sum())


def add_write_scope(cases, result):
    counts = {}
    for case, session in zip(cases, result['rows'], strict=True):
        for turn, row in zip(case['turns'], session['turns'], strict=True):
            condition = turn.get('condition', 'legacy')
            count = counts.setdefault(condition, Counter())
            target = row['expected_write']
            actual = row['written']
            count['turns'] += 1
            count['exact_subjects'] += actual.keys() == target.keys()
            count['extra_subjects'] += len(actual.keys() - target.keys())
            count['missing_subjects'] += len(target.keys() - actual.keys())
            count['exact_write'] += actual == target
    result['authorization'] = counts
    return result


def prove_controls(current, previous):
    if current['rows'] != previous['rows']:
        raise ValueError('The frozen baseline differs from the previous study')


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    base_paths = (args.checkpoint, args.layer22 / 'attention.pt', *(MODEL / name for name in FILES))
    sources = {path: digest(path) for path in (
        *base_paths, args.layer22 / 'comparison.json', args.update / 'gate.pt', args.update / 'result.json',
        args.previous / 'result.json', Path(__file__), Path('scripts/audit_spora_scoped_revision.py'),
        Path('scripts/audit_spora_relation_updates.py'), Path('scripts/audit_spora_stateful_revision.py'),
        Path('scripts/audit_spora_revision_span_evidence.py'), Path('spora/research_relation_updates.py'),
        Path('spora/research_relation_chain.py'),
    )}
    gate_pack = verified_weights(args.update, 'gate.pt', sources)
    prior = {Path(path).resolve(): value for path, value in gate_pack['sources'].items()}
    if any(prior.get(path.resolve()) != sources[path] for path in base_paths):
        raise ValueError('The frozen relation writer uses a different model')
    tokenizer, base, model, runtime, identity, layers = load_frozen_study(
        args.checkpoint, args.layer22, sources, (gate_pack,)
    )
    previous = json.loads((args.previous / 'result.json').read_text(encoding='utf-8'))
    if identity != previous['individual_sha256']:
        raise ValueError('Baseline results use another individual')
    width = base.config.hidden_size
    gate = RelationTurnGate(width).eval().requires_grad_(False)
    writer = RelationBinding(width).eval().requires_grad_(False)
    gate.load_state_dict(gate_pack['weights'], strict=True)
    writer.load_state_dict(gate_pack['candidate_writer'], strict=True)

    sessions = {
        'train': [*annotated('train'), *authorization_sessions('train', TRAIN)],
        'calibration': [*annotated('calibration'), *authorization_sessions('calibration', DEV)],
        'held': list(annotated('held')), 'fresh': list(fresh()),
        'challenge': list(contrast_sessions('challenge', CHALLENGE)),
        'joint': list(joint_sessions('joint', JOINT)),
        'new': list(authorization_sessions('new', NEW_ROSTERS)),
    }
    rosters = [{word for case in cases for field in ('topics', 'objects') for word in case[field]}
               for cases in sessions.values()]
    if any(a & b for i, a in enumerate(rosters) for b in rosters[i + 1:]):
        raise ValueError('Overlapping train, calibration and retained subjects')
    extractor = FrozenTurnFeatures(model, tokenizer, depth=23, single_sequence=True)
    with using(layers, 'recurrent'):
        hidden = {key: evidence_features(extractor, cases) for key, cases in sessions.items()}
    print('features', {key: len(cache) for key, cache in hidden.items()}, flush=True)
    head = SubjectAuthorization(width)
    train = subject_rows(sessions['train'], hidden['train'])
    data = tuple(torch.cat(column) for column in zip(*train.values(), strict=True))
    trace = fit(head, data)
    head.eval().requires_grad_(False)
    training_counts = data[-1].bincount(minlength=3).tolist()
    dev = subject_rows(sessions['calibration'], hidden['calibration'])
    with torch.inference_mode():
        dev_outputs = [head(*features).softmax(dim=-1) for *features, _ in dev.values()]
    expected = torch.cat([entry[-1] for entry in dev.values()])
    dev_probs = torch.cat(dev_outputs)
    thresholds = (.45, .55, .65, .75, .85, .90, .95)
    calibration = {threshold: authorization_rank(subject_predictions(dev_probs, threshold), expected)
                   for threshold in thresholds}
    cutoff = max(calibration, key=lambda threshold: (*calibration[threshold], threshold))
    weights = args.output / 'subject-authorization.pt'
    atomic_save({'weights': head.state_dict(), 'cutoff': cutoff,
                 'individual_sha256': identity, 'sources': {str(p): h for p, h in sources.items()}}, weights)
    head.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True)['weights'], strict=True)
    print('calibration', cutoff, calibration[cutoff], 'training counts', training_counts, flush=True)

    table = base.get_input_embeddings().weight.detach()[:, ::24].float().cpu().contiguous()
    readout = partial(bank_records, tokenizer=tokenizer)
    results = {}
    with torch.inference_mode():
        for key in ('held', 'fresh', 'challenge', 'joint', 'new'):
            cases, features = sessions[key], hidden[key]
            rows = subject_rows(cases, features)
            vector, allowed, _ = route_features(cases, features)
            confidence, raw = gate(vector, allowed).softmax(dim=-1).max(dim=-1)
            routes = torch.where(confidence >= gate_pack['cutoff'], raw, 0).tolist()
            probabilities = {entry: head(*features).softmax(dim=-1) for entry, (*features, _) in rows.items()}
            predicted = {entry: subject_predictions(probs, cutoff) for entry, probs in probabilities.items()}

            def write_policy(mode, text, relation, subjects, values, operands, sequence):
                entry = text, relation, subjects
                operations = rows[entry][-1] if mode == 'oracle' else predicted[entry]
                scores = writer(*(value.unsqueeze(0) for value in operands))[0]
                return scores.masked_fill(operations.eq(KEEP).unsqueeze(-1), -torch.inf)

            arms = {}
            for name in ('baseline', 'learned_subjects', 'oracle_subjects'):
                policy = None if name == 'baseline' else partial(write_policy, 'oracle' if name == 'oracle_subjects' else 'learned')
                result = replay(cases, features, routes, writer, table, tokenizer, span_policy=policy,
                                allow_partial=policy is not None, inspect_banks=readout)
                arms[name] = add_write_scope(cases, summarize(cases, result))
            if key in previous['splits']:
                prove_controls(arms['baseline'], previous['splits'][key]['baseline'])
            confusion = Counter(f'{int(a)}->{int(b)}' for entry, guess in predicted.items()
                                for a, b in zip(rows[entry][-1], guess, strict=True))
            results[key] = {'arms': arms, 'operation_confusion': confusion}
            print(key, {name: arm['summary'] for name, arm in arms.items()}, confusion, flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(digest(p) != h for p, h in sources.items()):
        raise ValueError('A frozen input or individual changed')
    store_json(args.output / 'result.json', {
        'splits': results, 'cutoff': cutoff, 'calibration': calibration, 'trace': trace,
        'training_counts': training_counts, 'individual_sha256': identity,
        'sources': {str(p): h for p, h in sources.items()}, 'weights_sha256': digest(weights),
        'seconds': perf_counter() - started, 'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('checkpoint', 'layer22', 'update', 'previous', 'output'):
        parser.add_argument(argument, type=Path)
    main(parser.parse_args())
