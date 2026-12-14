"""Calibrate a contextual draft decision against identical final user turns."""

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_draft_semantics import (
    CALIBRATION, FILES, HELD, MODEL, SEED, TRAIN, AutoTokenizer, CandidateSpanWriter, DraftSemanticActions,
    FrozenTurnFeatures, atomic_save, contrast_rows, digest, extend_positions, fit_actions, frozen_digest,
    load_full_streamed, load_integrated_runtime, load_recurrent_replacements, locations, predict,
    prepare, row, score, span_data, store_json, torch, using,
)
from scripts.spora_draft_direction_data import replay_transactions
from spora.research_draft_semantics import FactorizedDraftActions


TOPICS = {
    'train': TRAIN,
    'calibration': (
        (('点数', '换包装'), '晴波园'), (('巡夜', '取对讲机'), '枣水巷'),
        (('称茶叶', '封茶袋'), '棠雨房'), (('贴墙纸', '搬杂物'), '芦帆堂'),
    ),
    'held': (
        (('调望远镜', '换观测图'), '千帆台'), (('放排水泵', '铺电线'), '雀桥池'),
        (('看样衣', '量尺寸'), '栗花厅'), (('移香案', '张挂会旗'), '乔溪馆'),
        (('核水温', '换滤芯'), '玉涧站'), (('核对药盒', '清理标签'), '桃坪坊'),
        (('试扫地车', '搬防尘垫'), '榆沙院'), (('收火柴盒', '清点杯架'), '秋山屋'),
    ),
}
FORMS = {
    'train': (
        ('收到，就这么办。', '请把一整份草案定下来，等我答复再执行。',
         '准备把整份草案撤掉，等我答复再执行。',
         '两项都还要核对，答复之后也继续保留为草案。'),
        ('可以照你说的来。', '可以把两项安排正式提交，先请我最后点头。',
         '可以丢掉刚才两项改动，按原有地点走，先请我最后点头。',
         '可以先维持现有安排，并且继续保留草案以便讨论，先请我最后点头。'),
        ('行，按刚才的意思。', '等我说行，就让草案里的地点都生效。',
         '等我说行，就撤销这次拟好的变更，旧地点照办。',
         '等我说行，也暂时不提交，先等另一位的消息。'),
        ('没问题，按那个处理。', '我想采用新地点和另一处的草案地点，两处一起批准。',
         '我想弃用新地点和另一处的草案地点，两处一起撤销。',
         '我只想看看新地点和另一处的草案地点，全部留在预案里。'),
    ),
    'calibration': (
        ('那就依这个。', '待我回话后把此次的两个新地点一并落档。',
         '待我回话后收回两个地点的建议，现有安排照常。',
         '待我回话后仍为备选，不需要从草案转正式。'),
        ('好，就这么定。', '准备让手上两个待定地点一起替代当前的地点。',
         '准备搁掉手上两个待定地点，按已确认的地址办理。',
         '准备把两处都放着，等核实完再决定要怎么变。'),
    ),
    'held': (
        ('我同意你刚才说的。', '等答复到了，把草案列的两处都改成正式安排。',
         '等答复到了，把手上这份改址想法整份收起来，照原记录继续。',
         '即使答复到了，也先把整份安排挂在这里，等负责人过目。'),
        ('嗯，行。', '两处地点按草拟的版本走，方便的话最后帮我确认一下。',
         '两处还是按老安排走，地点改动这页可以丢弃，只差我最后答复。',
         '两处地点先暂停到下周，把这一页留着，我现在只答复能不能继续商量。'),
        ('按前面讲的执行。', '我核对过了，拟稿里这两个新地址都能启用，请等我一句话。',
         '我核对过了，拟稿里这两个新地址都不用了，丢掉提案，地点仍用现在的。',
         '我核对过了，这一页需要留在审核队列，谁也先别确认。'),
    ),
}
OPERATIONS = ('confirm', 'retract', 'none')


def examples(split, *, delay_evidence=False):
    for index, (roles, place) in enumerate(TOPICS[split]):
        for order in (roles, roles[::-1]):
            a, b = order
            for final, *histories in FORMS[split]:
                lead = f'{a}的新地点是{place}，{b}的新地点在草案里。两处暂时都还没有生效。'
                for action, previous in zip(OPERATIONS, histories, strict=True):
                    turns = [('user', lead), ('assistant', '我已看过草案。')]
                    distraction = [('user', '对了，今早有人送来一摞空纸箱。'),
                                   ('assistant', '明白，纸箱是另一件事。')]
                    if split == 'held' and index % 2 and not delay_evidence:
                        turns += distraction
                    turns += [('user', previous), ('assistant', '收到，等你回话。')]
                    antecedent = len(turns) - 2
                    if split == 'held' and index % 2 and delay_evidence:
                        turns += distraction
                    yield {**row(final, order, (), None, action), 'history': turns, 'antecedent': antecedent}


def contextual_features(extractor, rows, tokenizer):
    def text_input(item):
        history = [{'role': role, 'content': text} for role, text in item['history']]
        return tokenizer.apply_chat_template(history + [{'role': 'user', 'content': item['text']}],
                                             tokenize=False, add_generation_prompt=False)

    unique = {text_input(item): item['text'] for item in rows}
    lookup = {}
    keys = list(unique)
    for start in range(0, len(keys), 24):
        chunk = keys[start:start + 24]
        hidden = extractor(chunk)
        for text, states in zip(chunk, hidden, strict=True):
            final = unique[text]
            left = text.rfind(final)
            if left < 0:
                raise ValueError('Dialogue formatting changed the final use of the utterance')
            data = states[left:left + len(final)].float()
            data = torch.nn.functional.layer_norm(data, data.shape[-1:])
            lookup[text] = torch.cat((data.mean(dim=0), data[-1]))
    other, _ = prepare(extractor, rows)
    return torch.stack([lookup[text_input(item)] for item in rows]), *other[1:]


@torch.inference_mode()
def axes(head, data):
    intent, direction, scope, _ = head.components(*data[:2])
    direct_confidence, direct = direction.softmax(dim=-1).max(dim=-1)
    scope_confidence, scopes = scope.softmax(dim=-1).max(dim=-1)
    return list(zip(intent.softmax(dim=-1)[:, 1].tolist(), direct_confidence.tolist(), direct.tolist(),
                    scope_confidence.tolist(), scopes.tolist(), strict=True))


def decide(scores, cutoffs, fallback):
    permission, direction, scope = cutoffs
    outputs = []
    for (allow, certainty, kind, extent, partial), old in zip(scores, fallback, strict=True):
        # The contextual probe handles whole-draft transitions. Older state handles
        # explicit stage and single-item instructions in the separate legacy route.
        if allow >= permission and certainty >= direction and kind == 2:
            outputs.append(('retract', None, None, 1., 1.))
        elif allow >= permission and certainty >= direction and kind == 1 and extent >= scope and partial == 0:
            outputs.append(('confirm', None, None, 1., 1.))
        else:
            outputs.append(old)
    return outputs


def audit(rows, predictions, *, matched):
    outcome = score(rows, predictions, 0.)
    outcome['transactions'] = replay_transactions(outcome['rows'])
    if matched:
        size = len(OPERATIONS)
        samples = outcome['rows']
        outcome['summary']['groups'] = len(samples) // size
        outcome['summary']['full_groups'] = sum(
            all(item['expected'] == item['actual'] for item in samples[idx:idx + size])
            for idx in range(0, len(samples), size))
        distractors = [item for item in samples if len(item['history']) > 4]
        outcome['summary']['distractor_total'] = len(distractors)
        outcome['summary']['distractor_correct'] = sum(item['expected'] == item['actual'] for item in distractors)
    return outcome


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[1]
    original = args.initial / 'draft-heads.pt'
    factor = args.direction / 'operations.pt'
    original_report = args.initial / 'result.json'
    factor_report = args.direction / 'result.json'
    paths = (Path(__file__), root / 'scripts/audit_spora_draft_semantics.py', root / 'spora/research_draft_semantics.py',
             root / 'scripts/spora_draft_direction_data.py', root / 'spora/research_role_drafts.py',
             args.checkpoint, args.layer22 / 'attention.pt', args.layer22 / 'comparison.json', original,
             factor, original_report, factor_report, *(MODEL / file for file in FILES))
    sources = {str(path): digest(path) for path in paths}
    for report, weights in ((original_report, original), (factor_report, factor)):
        if json.loads(report.read_text(encoding='utf-8'))['weights_sha256'] != sources[str(weights)]:
            raise ValueError('Unverified source weights')
    saved = torch.load(original, weights_only=True, map_location='cpu')
    previous = torch.load(factor, weights_only=True, map_location='cpu')
    for source in (saved, previous):
        verified = {Path(path).resolve(): checksum for path, checksum in source['sources'].items()}
        if any(verified[path.resolve()] != sources[str(path)] for path in
               (args.checkpoint, args.layer22 / 'attention.pt', *(MODEL / file for file in FILES))):
            raise ValueError('A reused head belongs to a different backbone')

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(stage_output_projection=True)
    rotary = model.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, model, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < 2048:
        extend_positions(decoder, rotary, 2048)
    identity = frozen_digest(runtime.organism, runtime.state)
    if saved['individual_sha256'] != identity or previous['individual_sha256'] != identity:
        raise ValueError('An audited head belongs to a different individual')
    replacements = load_recurrent_replacements(decoder, (args.layer22,), sources[str(args.checkpoint)])
    if tuple(replacements) != (22,):
        raise ValueError('Expected one recurrent layer at index 22')
    rows = {split: list(examples(split, delay_evidence=args.antecedent)) for split in ('train', 'calibration', 'held')}
    contexts = {split: set(item for case in cases for item in case['roles']) for split, cases in rows.items()}
    if any(contexts[left] & contexts[right] for left, right in
           (('train', 'calibration'), ('calibration', 'held'), ('train', 'held'))):
        raise ValueError('Action pair overlaps between splits')
    legacy = {'legacy_calibration': list(contrast_rows(CALIBRATION, held=False)),
              'legacy_held': list(contrast_rows(HELD, held=True))}
    width, device = model.config.hidden_size, model.device
    span = CandidateSpanWriter(40, feature_width=width, fields=('place',)).to(device).eval().requires_grad_(False)
    span.load_state_dict(saved['span'], strict=True)
    baseline = DraftSemanticActions(width).eval().requires_grad_(False)
    baseline.load_state_dict(saved['actions'], strict=True)
    extractor = FrozenTurnFeatures(decoder, tokenizer, depth=23, single_sequence=True)
    matched, bare, old_data, prior = {}, {}, {}, {}
    with using(replacements, 'recurrent'):
        for split, cases in rows.items():
            if args.antecedent:
                latest = [{**item, 'text': next(text for speaker, text in reversed(item['history']) if speaker == 'user')}
                          for item in cases]
                relevant = [{**item, 'text': item['history'][item['antecedent']][1]} for item in cases]
                # Keep role metadata from the final turn so only the history input varies.
                original, _ = prepare(extractor, cases)
                last_features, _ = prepare(extractor, latest)
                relevant_features, _ = prepare(extractor, relevant)
                bare[split], matched[split] = ((features[0], *original[1:])
                                              for features in (last_features, relevant_features))
            else:
                bare[split], _ = prepare(extractor, cases)
                matched[split] = contextual_features(extractor, cases, tokenizer)
            prior[split] = [('none', None, None, 1., 1.)] * len(cases)
            print('context features', split, len(cases), flush=True)
        for split, cases in legacy.items():
            old_data[split], hidden = prepare(extractor, cases)
            places = locations(span, span_data(cases, hidden), cases, device, abstain=False)
            predictions = predict(baseline, old_data[split], cases, places, state=True)
            prior[split] = [(*item['actual'], 1., 1.) for item in score(cases, predictions, saved['threshold'])['rows']]

    seed = FactorizedDraftActions(width)
    seed.load_state_dict(previous['arms']['factorized']['weights'], strict=True)
    choices = ((p, d, s) for p in (.5, .6, .7, .8, .9) for d in (.5, .6, .7, .8, .9) for s in (.5, .6, .7, .8))
    choices = tuple(choices)
    results = {'legacy_baseline': audit(legacy['legacy_held'], prior['legacy_held'], matched=False)}
    arms = {}
    candidates = (('latest_user', bare), ('selected_evidence', matched)) if args.antecedent else (
        ('last_turn', bare), ('full_context', matched))
    for arm, features in candidates:
        head = deepcopy(seed)
        loss = fit_actions(head, features['train'], state=True, epochs=16)
        head.eval()
        calibrations = axes(head, features['calibration'])

        def rank(cutoffs):
            predictions = decide(calibrations, cutoffs, prior['calibration'])
            summary = score(rows['calibration'], predictions, 0.)['summary']
            return (summary['correct_write'] - 2 * summary['incorrect_write'], summary['correct'],
                    -summary['incorrect_write'], sum(cutoffs))

        cutoffs = max(choices, key=rank)
        arms[arm] = {'weights': head.state_dict(), 'cutoffs': cutoffs}
        results[arm] = {'calibrated_cutoffs': cutoffs, 'last_loss': loss}
        for split in ('calibration', 'held'):
            results[arm][split] = audit(rows[split], decide(axes(head, features[split]), cutoffs, prior[split]), matched=True)
        for split, cases in legacy.items():
            # An unlinked single turn has no dialogue evidence. The draft's proven
            # direct path owns it; score a forced contextual route as an ablation.
            results[arm][split] = audit(cases, prior[split], matched=False)
            results[arm][split + '_forced_context'] = audit(
                cases, decide(axes(head, old_data[split]), cutoffs, prior[split]), matched=False)
        print(arm, cutoffs, results[arm]['held']['summary'], flush=True)

    out = args.output / 'context-heads.pt'
    atomic_save({'arms': arms, 'sources': sources, 'individual_sha256': identity, 'feature_depth': 23}, out)
    restored = torch.load(out, weights_only=True, map_location='cpu')
    for name, data in candidates:
        entry = restored['arms'][name]
        seed.load_state_dict(entry['weights'], strict=True)
        predicted = decide(axes(seed.eval(), data['held']), entry['cutoffs'], prior['held'])
        if audit(rows['held'], predicted, matched=True) != results[name]['held']:
            raise ValueError('Replayed contextual predictions differ')
    if identity != frozen_digest(runtime.organism, runtime.state) or any(digest(Path(k)) != v for k, v in sources.items()):
        raise ValueError('An experiment input changed during execution')
    store_json(args.output / 'result.json', {
        'arms': results, 'examples': {key: len(group) for key, group in rows.items()},
        'weights_sha256': digest(out), 'sources': sources, 'individual_sha256': identity,
        'seconds': perf_counter() - started, 'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
    })


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ('checkpoint', 'layer22', 'initial', 'direction', 'output'):
        cli.add_argument(field, type=Path)
    cli.add_argument('--antecedent', action='store_true', help='Compare the latest utterance with the annotated earlier evidence')
    main(cli.parse_args())
