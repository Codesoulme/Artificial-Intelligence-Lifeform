"""Test whether localized Chinese evidence separates new, retired and unsupported values."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter

from torch import nn
from torch.nn import functional as F

from scripts.audit_spora_relation_updates import (
    DEV, FILES, MODEL, SEED, TRAIN, AutoTokenizer, FrozenTurnFeatures, RelationBinding, RelationTurnGate,
    atomic_save, atoms, digest, evidence_features, extend_positions, frozen_digest, load_full_streamed,
    load_integrated_runtime, load_recurrent_replacements, pair_inputs, replay, route_features, span,
    store_json, torch, using,
)
from scripts.audit_spora_stateful_revision import RevisionMode, annotated, fresh, infer, select_revision_args

UNSUPPORTED, RETIRED, WRITE = range(3)
CHALLENGE = (
    ('青曲班', '芒溪班', '余墨筒', '漆星筒', '164912', '369021'),
    ('延沙队', '齐漠队', '正木盘', '圆苔盘', '781521', '623082'),
    ('耳桥组', '月岚组', '明钱匣', '折春匣', '641379', '309456'),
    ('湖间班', '微兰班', '薄蜡夹', '新桃夹', '134507', '705926'),
)
WORDING = {
    'train': (
        '将{a}安排用{p}，{b}安排用{q}。',
        '为{p}登记标号{x}，为{q}登记标号{y}。',
        '新的{u}号给{q}，之前的{y}号予以注销。',
        '{q}贴过的{y}号现在取消，换上{u}。',
        '批准{q}贴{v}号，立即执行。',
        '曾作废的{y}号不恢复；{q}这件改贴{w}。',
        '先把{q}换为{h}的建议记录下来，但别改现有编号。',
        '{a}停止用{p}，从现在开始用{q}。',
        '{q}从今天起供{a}用，{p}取消分配。',
        '请转述「{a}换成{p}」，不要更新档案。',
        '确认{q}原来的{w}继续用，不换{h}。',
    ),
    'calibration': (
        '抄进正式清单：{p}交{a}，{q}交{b}。',
        '两件贴签分别为{p}的{x}和{q}的{y}，确认入账。',
        '决定给{q}生效的是{u}，旧签{y}撤掉。',
        '从台账删去{q}原签{y}，这一格以{u}为准。',
        '请把{q}这行的标识重填为{v}。',
        '旧签{y}已经报废，仍不恢复；{q}现将标识更新为{w}。',
        '草稿里说要用{h}给{q}，审核前继续用现签。',
        '之前给{a}的{p}用不上了，安排{q}过去顶上。',
        '安排变了，{q}以后归{a}，不要再把{p}分过去。',
        '转告一下，有人提议把{a}分配为{p}，定案以前禁止调整。',
        '确认维持{q}原有标签{w}；关于{h}只是打听。',
    ),
    'challenge': (
        '按这份定下来了：{a}拿{p}，另外{b}领{q}。',
        '照正式标签录：{p}是{x}号，{q}是{y}号。',
        '{u}这张贴到{q}上生效，此前那张{y}销掉。',
        '{q}的{y}那张剪掉，今后认{u}这一号。',
        '正式签字了，{q}标为{v}，从此就认这个码。',
        '归档的老号{y}留作废标本，今天给{q}生效的号码是{w}。',
        '讨论时提到过{q}或许该用{h}号。谁同意过这件事？',
        '{a}此前领的{p}已收回，新的交接物是{q}。',
        '改由{q}交付给{a}，至于{p}，这次从名单撤下。',
        '有人说可以给{a}恢复到{p}，你只回答这句话是谁说的。',
        '给{q}的标签继续认{w}，请不要把试印稿的{h}拿去生效。',
    ),
}


def contrast_sessions(split, records):
    offset = {'train': 100000, 'calibration': 200000, 'challenge': 300000}[split]
    for index, record in enumerate(records):
        for reverse in (False, True):
            a, b, p, q, x, y = record
            if reverse:
                a, b, p, q, x, y = b, a, q, p, y, x
            u, v, w, h = [str(offset + index * 100 + 10 * reverse + i) for i in (13, 28, 51, 79)]
            codes = (u, v, w, h)
            if len(set(codes + (x, y))) != 6:
                raise ValueError('Duplicate code within contrast session')
            text = [pattern.format(a=a, b=b, p=p, q=q, x=x, y=y, u=u, v=v, w=w, h=h)
                    for pattern in WORDING[split]]
            rows = (
                (text[0], 1, 1, {a: p, b: q}, {}, 'initial'),
                (text[1], 2, 1, {p: x, q: y}, {}, 'initial'),
                (text[2 + reverse], 2, 2, {q: u}, {q: y}, 'current_present'),
                (text[4], 2, 2, {q: v}, {}, 'current_absent'),
                (text[5], 2, 2, {q: w}, {q: y}, 'past_distractor'),
                (text[6], 0, 0, {}, {}, 'speculation'),
                (text[7 + reverse], 1, 2, {a: q}, {a: p}, 'current_present'),
                (text[9], 0, 0, {}, {}, 'reported_speech'),
                (text[10], 0, 0, {}, {}, 'reaffirmation'),
            )
            yield {'topics': (a, b), 'objects': (p, q), 'turns': [
                dict(text=s, type=kind, mode=mode, update=update, retired=retired, condition=condition)
                for s, kind, mode, update, retired, condition in rows
            ]}


class SpanCommitment(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.projections = nn.ModuleList(nn.Linear(hidden, 48) for _ in range(4))
        self.score = nn.Sequential(nn.Linear(48 * 5 + 4, 64), nn.GELU(), nn.Linear(64, 3))

    def forward(self, subjects, values, clause_ends, turn_ends, position):
        def project(values, layer):
            return layer(F.layer_norm(values.float(), values.shape[-1:]))

        left, right, clause, turn = [project(x, layer) for x, layer in zip(
            (subjects, values, clause_ends, turn_ends), self.projections, strict=True
        )]
        return self.score(torch.cat((left, right, clause, turn, left * right, position.float()), dim=-1))


def pair_features(text, values, operands, hidden):
    subjects, candidates, positions = operands
    ends = []
    for value in values:
        _, end = span(text, value)
        punctuation = re.search(r'[，；。！？]', text[end:])
        ends.append(end + punctuation.start() if punctuation else len(text) - 1)
    shape = (len(subjects), len(values), hidden.shape[-1])
    return (subjects[:, None].expand(shape), candidates[None, :].expand(shape),
            hidden[ends][None, :].expand(shape), hidden[-1].expand(shape), positions)


def pair_targets(turn, relation, subjects, values):
    targets = torch.zeros(len(subjects), len(values), dtype=torch.long)
    if relation != turn['type']:
        return targets
    for i, subject in enumerate(subjects):
        committed = turn['update'].get(subject)
        retired = turn.get('retired', {}).get(subject)
        if 'retired' not in turn and turn['mode'] == 2 and len(turn['update']) == 1 and len(values) == 2:
            retired = next((value for value in values if committed and value != committed), None)
        if committed is not None:
            targets[i, values.index(committed)] = WRITE
        if retired is not None:
            targets[i, values.index(retired)] = RETIRED
    return targets


def training_rows(cases, hidden):
    observations = []
    for case in cases:
        for turn in case['turns']:
            text = turn['text']
            sequence = hidden[text]
            for relation, (subjects, values) in enumerate(atoms(text, case), start=1):
                if not subjects or not values:
                    continue
                operands = pair_inputs(text, sequence, subjects, values)
                features = pair_features(text, values, operands, sequence)
                targets = pair_targets(turn, relation, subjects, values)
                observations.append((*[x.flatten(0, 1) for x in features], targets.flatten()))
    return tuple(torch.cat(columns) for columns in zip(*observations, strict=True))


def fit(head, data):
    *features, labels = data
    rng = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001)
    weights = labels.bincount(minlength=3).float().rsqrt()
    losses = []
    for _ in range(26):
        trace = []
        for row in torch.randperm(len(labels), generator=rng).split(32):
            loss = F.cross_entropy(head(*(x[row] for x in features)), labels[row], weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            trace.append(float(loss.detach()))
        losses.append(sum(trace) / len(trace))
    return losses


def verified_weights(directory, filename, sources):
    path = directory / filename
    expectation = json.loads((directory / 'result.json').read_text(encoding='utf-8'))
    if expectation['weights_sha256'] != sources[path]:
        raise ValueError(f'Unverified weights {path}')
    return torch.load(path, weights_only=True, map_location='cpu')


def condition_counts(cases, result):
    counts = {}
    for case, session in zip(cases, result['rows'], strict=True):
        for turn, outcome in zip(case['turns'], session['turns'], strict=True):
            group = counts.setdefault(turn.get('condition', 'legacy'), Counter())
            group['total'] += 1
            group['write_exact'] += outcome['written'] == outcome['expected_write']
            group['state_exact'] += outcome['answer'] == outcome['expected_answer']
    return counts


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    base_inputs = (args.checkpoint, args.layer22 / 'attention.pt', *(MODEL / name for name in FILES))
    sources = {path: digest(path) for path in (
        *base_inputs, args.layer22 / 'comparison.json', Path(__file__),
        Path('scripts/audit_spora_relation_updates.py'), Path('scripts/audit_spora_stateful_revision.py'),
        Path('spora/research_relation_updates.py'), Path('spora/research_relation_chain.py'),
        args.update / 'gate.pt', args.update / 'result.json',
        args.previous / 'revision-mode.pt', args.previous / 'result.json',
    )}
    gate_pack = verified_weights(args.update, 'gate.pt', sources)
    mode_pack = verified_weights(args.previous, 'revision-mode.pt', sources)
    for pack in (gate_pack, mode_pack):
        prior = {Path(path).resolve(): value for path, value in pack['sources'].items()}
        if any(prior.get(path.resolve()) != sources[path] for path in base_inputs):
            raise ValueError('The write policy uses different base inputs')

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    model = runtime.decoder.eval().requires_grad_(False)
    if model.position_table_max_position < 2048:
        extend_positions(model, rotary, 2048)
    identity = frozen_digest(runtime.organism, runtime.state)
    if any(identity != pack['individual_sha256'] for pack in (gate_pack, mode_pack)):
        raise ValueError('Writer was trained with another individual')
    layers = load_recurrent_replacements(model, (args.layer22,), sources[args.checkpoint])
    if tuple(layers) != (22,):
        raise ValueError('Expected the layer 22 candidate')

    groups = {key: list(annotated(key)) for key in ('train', 'calibration', 'held')}
    groups['fresh'] = list(fresh())
    groups['train'].extend(contrast_sessions('train', TRAIN))
    groups['calibration'].extend(contrast_sessions('calibration', DEV))
    groups['challenge'] = list(contrast_sessions('challenge', CHALLENGE))
    words = [{word for case in cases for key in ('topics', 'objects') for word in case[key]} for cases in groups.values()]
    if any(a & b for i, a in enumerate(words) for b in words[i + 1:]):
        raise ValueError('A test subject or object overlaps another partition')
    extractor = FrozenTurnFeatures(model, tokenizer, depth=23, single_sequence=True)
    with using(layers, 'recurrent'):
        cache = {key: evidence_features(extractor, cases) for key, cases in groups.items()}
    width = base.config.hidden_size
    gate = RelationTurnGate(width).eval().requires_grad_(False)
    writer = RelationBinding(width).eval().requires_grad_(False)
    mode = RevisionMode(width).eval().requires_grad_(False)
    gate.load_state_dict(gate_pack['weights'], strict=True)
    writer.load_state_dict(gate_pack['candidate_writer'], strict=True)
    mode.load_state_dict(mode_pack['weights'], strict=True)

    head = SpanCommitment(width)
    data = training_rows(groups['train'], cache['train'])
    trace = fit(head, data)
    train_counts = data[-1].bincount(minlength=3).tolist()
    head.eval().requires_grad_(False)
    print('trained', train_counts, 'loss', trace[0], trace[-1], flush=True)
    table = base.get_input_embeddings().weight.detach()[:, ::24].float().cpu().contiguous()

    @torch.inference_mode()
    def evaluate(key, cutoffs, packed=False):
        cases, hidden = groups[key], cache[key]
        vector, allowed, _ = route_features(cases, hidden)
        confidence, raw = gate(vector, allowed).softmax(-1).max(-1)
        labels = torch.where(confidence.ge(gate_pack['cutoff']), raw, 0).tolist()
        modes = infer(mode, vector, mode_pack['cutoff']).tolist()
        routed, revisions = select_revision_args(labels, modes)
        scores = {}

        def policy(cutoff):
            def select(text, label, subjects, values, operands, sequence):
                index = text, label, subjects, values
                if index not in scores:
                    scores[index] = head(*pair_features(text, values, operands, sequence)).softmax(-1)
                probabilities = scores[index]
                return probabilities[..., WRITE].masked_fill(
                    (probabilities.argmax(-1) != WRITE) | (probabilities[..., WRITE] < cutoff), -torch.inf
                )
            return select

        def run(routes, *, revisions=None, span_policy=None):
            return replay(cases, hidden, routes, writer, table, tokenizer, revisions=revisions, span_policy=span_policy)

        if not packed:
            def rank(result):
                summary = result['summary']
                false_writes = summary['no_write_turns'] - summary['no_write_exact']
                return summary.get('write_exact', 0) - 2 * false_writes, summary['all_answers_exact'], -false_writes
            return {cutoff: rank(run(labels, span_policy=policy(cutoff))) for cutoff in cutoffs}
        cutoff, = cutoffs
        arms = {
            'gate': run(labels),
            'previous_state_aware': run(routed, revisions=revisions),
            'gate_and_span': run(labels, span_policy=policy(cutoff)),
            'state_aware_and_span': run(routed, revisions=revisions, span_policy=policy(cutoff)),
        }
        *features, targets = training_rows(cases, hidden)
        guesses = head(*features).argmax(-1)
        return {'arms': arms, 'conditions': {name: condition_counts(cases, arm) for name, arm in arms.items()},
                'span_confusion': dict(Counter(f'{a}->{b}' for a, b in zip(targets.tolist(), guesses.tolist(), strict=True)))}

    calibration = evaluate('calibration', (.45, .55, .65, .75, .85))
    cutoff = max(calibration, key=lambda threshold: (*calibration[threshold], threshold))
    weights = args.output / 'span-evidence.pt'
    atomic_save({'weights': head.state_dict(), 'cutoff': cutoff, 'individual_sha256': identity,
                 'sources': {str(path): value for path, value in sources.items()}}, weights)
    head.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu')['weights'], strict=True)
    results = {}
    for key in ('held', 'fresh', 'challenge'):
        results[key] = evaluate(key, (cutoff,), packed=True)
        print(key, {name: item['summary'] for name, item in results[key]['arms'].items()},
              results[key]['span_confusion'], flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(digest(p) != h for p, h in sources.items()):
        raise ValueError('A frozen input or individual changed')
    store_json(args.output / 'result.json', {'splits': results, 'cutoff': cutoff, 'calibration': calibration,
               'training_counts': train_counts, 'trace': trace, 'individual_sha256': identity,
               'weights_sha256': digest(weights), 'sources': {str(path): value for path, value in sources.items()},
               'seconds': perf_counter() - started, 'peak_cuda_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('checkpoint', 'layer22', 'update', 'previous', 'output'):
        parser.add_argument(argument, type=Path)
    main(parser.parse_args())
