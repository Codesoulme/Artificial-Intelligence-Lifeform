"""Evaluate self-selected draft evidence on topic shifts, supersession and abstention."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from torch.nn import functional as F

from scripts.audit_spora_contextual_draft import axes, decide
from scripts.audit_spora_draft_semantics import (
    FILES, MODEL, SEED, TRAIN, AutoTokenizer, FrozenTurnFeatures, atomic_save, digest, extend_positions,
    frozen_digest, load_full_streamed, load_integrated_runtime, load_recurrent_replacements,
    prepare, row, score, store_json, torch, using,
)
from scripts.spora_draft_direction_data import replay_transactions
from spora.research_draft_evidence import DraftEvidenceSelector, select_evidence
from spora.research_draft_semantics import FactorizedDraftActions


CLASSES = ('confirm', 'retract', 'none')
TOPICS = {
    'train': TRAIN,
    'calibration': (
        (('挂窗帘', '打孔'), '松夕屋'), (('领工具', '抄序号'), '枫石亭'),
        (('拆栏板', '放绳索'), '银鹊台'), (('扫门厅', '搬衣钩'), '榴叶堂'),
    ),
    'held': (
        (('磨刀片', '取砂轮'), '水栎园'), (('擦展柜', '摆瓷器'), '茶山苑'),
        (('测回声', '记仪表'), '青宿台'), (('晾抄本', '拆版芯'), '苇林馆'),
        (('拴胶管', '补油漆'), '萱湾房'), (('捋导线', '装外壳'), '枇杷巷'),
        (('刷名牌', '翻座单'), '月璧厅'), (('掂豆袋', '称空罐'), '沂柳坊'),
    ),
}
# The same two roles and place appear in the three operative variants and the quote.
# Keep the verb families separate across data partitions.
FRAMES = {
    'train': (
        ('可以，接着办。', '等我回话，把{a}在{p}和{b}两项新地点一并确认。',
         '等我回话，撤销{a}在{p}和{b}的两项草案，保持旧地点。',
         '等我回话也不提交{a}在{p}这组和{b}的改动，两处草案先留着。',
         '别人问过「{a}在{p}和{b}两项能不能确认」，只把问题念一遍。'),
        ('好，照那个。', '{a}的{p}和{b}的地点先留到我回应，然后两份新安排都落档。',
         '{a}的{p}和{b}的地点是提案，我回应后把这份改动扔掉。',
         '{a}的{p}和{b}的地点先不正式登记，暂停之前的批准，草案继续留着。',
         '他复述的是「{a}的{p}和{b}的地点是提案」，和正式安排无关。'),
    ),
    'calibration': (
        ('那就按这一套。', '{a}和{b}的安排可以照这版改，{a}照{p}，整组等我同意再批准。',
         '{a}和{b}的安排继续用上一版，{p}两项拟稿到我同意时收回。',
         '{a}和{b}的新地址{p}那版都还要审，取消立即生效的授权，拟稿留作待审。',
         '只是问一下，{a}在{p}和{b}的草案能一并批准吗？'),
        ('嗯，就这个。', '这次{a}在{p}的改动与{b}的改动一块生效，我答复就是正式通知。',
         '这次{a}在{p}的改动与{b}的改动都不要了，我答复后就使用旧的。',
         '这次{a}在{p}的改动与{b}的改动先保留草拟状态，即便我答复也等待。',
         '小陈说「{a}在{p}和{b}的改动一块生效」，我仅转述。'),
    ),
    'held': (
        ('那按你听到的来。', '等我点头，{a}挪到{p}，{b}也照新稿，整页现在都可以敲定。',
         '我说行以后，{a}那笔{p}与{b}那笔都划掉，照原安排。',
         '先叫停审批，{a}在{p}和{b}这两笔都挂在待审栏，等复核再说。',
         '顺便帮我转告同事，他说过「{a}挪到{p}，{b}也照新稿」，我还在考虑。'),
        ('就按前面议定的做。', '{a}的新址{p}连同{b}一起改用拟定版本，等我说话，两笔都开始生效。',
         '{a}的新址{p}连同{b}按旧表办理，手上的这份新稿等我答复后一并销掉。',
         '{a}的新址{p}连同{b}延后决定，整页备审，不论我怎么回答都不要马上落地。',
         '假如说「{a}的新址{p}连同{b}按旧表办理，手上的这份新稿销掉」，会有什么影响？'),
        ('我这边同意了。', '手头要批准的是{a}用{p}还有{b}用草案地点，我回复后请落实整张安排。',
         '手头这张有{a}用{p}还有{b}的只是草稿，我回复后整张丢弃，继续当前地址。',
         '本来要批准{a}用{p}还有{b}，现在授权先收回，暂时让草案留在桌上。',
         '帮我改写「手头要批准的是{a}用{p}还有{b}用草案地点」，原句别当真。'),
    ),
}
DISTRACTORS = {
    'train': ('箱子里还有两块备用木板。', '另一个活动的两条草案都提交吧。'),
    'calibration': ('把纸袋递给前台就行。', '另一个活动已经过审批，那边的新安排今天可以落实。'),
    'held': ('另外，楼下那摞空纸箱有水印。', '别的会场两处地点也改了，等我答复就把那边的草稿全部取消。'),
}


def examples(split):
    distraction, other = DISTRACTORS[split]
    for index, ((a, b), place) in enumerate(TOPICS[split]):
        for form in FRAMES[split]:
            final, *alternatives, quote = (text.format(a=a, b=b, p=place) for text in form)
            for kind, action in enumerate(CLASSES):
                current = alternatives[kind]
                stale = alternatives[(kind + 1) % len(CLASSES)]
                # In half the topics, quote follows the latest valid decision.
                history = (distraction, stale, current, quote) if index % 2 else (stale, other, current, distraction)
                yield {**row(final, (a, b), (), None, action), 'history': history, 'active': 2,
                       'eligible': (False, True, True, False) if index % 2 else (True, False, True, False),
                       'stale': 1 if index % 2 else 0, 'case': 'superseded'}
                history = (quote, distraction, current, other) if index % 2 else (other, current, quote, distraction)
                yield {**row(final, (a, b), (), None, action), 'history': history,
                       'active': 2 if index % 2 else 1,
                       'eligible': (False, False, True, False) if index % 2 else (False, True, False, False),
                       'stale': None, 'case': 'single'}
            yield {**row(final, (a, b), (), None), 'history': (distraction, other, quote, distraction),
                   'active': -1, 'eligible': (False,) * 4, 'stale': None, 'case': 'absent'}


def extract(extractor, cases):
    texts = list(dict.fromkeys(text for item in cases for text in item['history']))
    pooled = {}
    for offset in range(0, len(texts), 24):
        chunk = texts[offset:offset + 24]
        features, _ = prepare(extractor, [row(text, cases[0]['roles'], (), None) for text in chunk])
        pooled.update(zip(chunk, features[0], strict=True))
    turns = torch.stack([torch.stack([pooled[text] for text in item['history']]) for item in cases])
    bindings = torch.tensor([[[float(name in text) for name in item['roles']] for text in item['history']]
                             for item in cases])
    labels = torch.tensor([item['eligible'] for item in cases], dtype=torch.float32)
    return turns, bindings, labels


def fit(selector, data):
    turns, bindings, expected = data
    rng = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.AdamW(selector.parameters(), lr=0.0007)
    weights = (1 - expected.mean()) / expected.mean()
    for _ in range(24):
        for ids in torch.randperm(len(turns), generator=rng).split(16):
            logits = selector(turns[ids], bindings[ids])
            loss = F.binary_cross_entropy_with_logits(logits, expected[ids], pos_weight=weights)
            if not bool(torch.isfinite(loss)):
                raise ValueError('Nonfinite evidence loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return float(loss.detach())


@torch.inference_mode()
def all_operations(head, data, cutoffs):
    turns = data[0]
    metadata = torch.tensor([[0, 0, 0, 1, 0], [0, 0, 0, 0, 0]], dtype=torch.float32)
    metadata = metadata.expand(turns.shape[0] * turns.shape[1], -1, -1)
    fallback = ('none', None, None, 1., 1.)
    proposed = decide(axes(head, (turns.flatten(0, 1), metadata)), cutoffs, [fallback] * len(metadata))
    return [proposed[offset:offset + turns.shape[1]] for offset in range(0, len(proposed), turns.shape[1])]


def evidence_summary(cases, indices):
    counts = Counter(total=len(cases), exact=0, stale_selected=0, absent_total=0, absent_rejected=0,
                     eligible_selected=0, active_total=0, active_found=0)
    for item, chosen in zip(cases, indices, strict=True):
        expected = item['active']
        counts['exact'] += chosen == expected
        counts['eligible_selected'] += chosen >= 0 and item['eligible'][chosen]
        counts['stale_selected'] += chosen == item['stale']
        counts['absent_total'] += expected == -1
        counts['absent_rejected'] += expected == chosen == -1
        counts['active_total'] += expected >= 0
        counts['active_found'] += expected == chosen and expected >= 0
    return dict(counts)


def evaluate(cases, indices, candidate_actions):
    fallback = ('none', None, None, 1., 1.)
    predictions = [options[index] if index >= 0 else fallback
                   for index, options in zip(indices, candidate_actions, strict=True)]
    result = score(cases, predictions, 0.)
    result['evidence'] = evidence_summary(cases, indices)
    result['transactions'] = replay_transactions(result['rows'])
    for item, selected in zip(result['rows'], indices, strict=True):
        item['selected_turn'] = selected
    return result


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[1]
    weights = args.antecedent / 'context-heads.pt'
    reference = args.antecedent / 'result.json'
    paths = (Path(__file__), root / 'scripts/audit_spora_draft_semantics.py',
             root / 'scripts/audit_spora_contextual_draft.py', root / 'scripts/spora_draft_direction_data.py',
             root / 'spora/research_draft_evidence.py', root / 'spora/research_draft_semantics.py',
             args.checkpoint, args.layer22 / 'attention.pt', args.layer22 / 'comparison.json',
             weights, reference, *(MODEL / file for file in FILES))
    sources = {str(path): digest(path) for path in paths}
    if json.loads(reference.read_text(encoding='utf-8'))['weights_sha256'] != sources[str(weights)]:
        raise ValueError('Unverified antecedent decoder')
    saved = torch.load(weights, map_location='cpu', weights_only=True)
    if saved['feature_depth'] != 23:
        raise ValueError('Unexpected feature depth')
    original = {Path(path).resolve(): checksum for path, checksum in saved['sources'].items()}
    if any(original[path.resolve()] != sources[str(path)] for path in
           (args.checkpoint, args.layer22 / 'attention.pt', *(MODEL / file for file in FILES))):
        raise ValueError('Antecedent decoder belongs to a different backbone')

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(stage_output_projection=True)
    rotary = model.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, model, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < 2048:
        extend_positions(decoder, rotary, 2048)
    identity = frozen_digest(runtime.organism, runtime.state)
    if saved['individual_sha256'] != identity:
        raise ValueError('Antecedent decoder belongs to a different individual')
    replacements = load_recurrent_replacements(decoder, (args.layer22,), sources[str(args.checkpoint)])
    if tuple(replacements) != (22,):
        raise ValueError('Expected one recurrent layer at index 22')
    groups = {key: list(examples(key)) for key in ('train', 'calibration', 'held')}
    roles = [{name for item in cases for name in item['roles']} for cases in groups.values()]
    if any(left & right for i, left in enumerate(roles) for right in roles[i + 1:]):
        raise ValueError('Role names cross the experimental partitions')
    extractor = FrozenTurnFeatures(decoder, tokenizer, depth=23, single_sequence=True)
    features = {}
    with using(replacements, 'recurrent'):
        for key, cases in groups.items():
            features[key] = extract(extractor, cases)
            print('evidence features', key, len(cases), flush=True)

    width = model.config.hidden_size
    selector = DraftEvidenceSelector(2 * width)
    loss = fit(selector, features['train'])
    selector.eval().requires_grad_(False)
    policy = FactorizedDraftActions(width).eval().requires_grad_(False)
    record = saved['arms']['selected_evidence']
    policy.load_state_dict(record['weights'], strict=True)
    thresholds = tuple(i / 20 for i in range(6, 20))
    calibration = groups['calibration']
    dev_scores = selector(*features['calibration'][:2])

    def choose(threshold, *, latest):
        indices = select_evidence(dev_scores, threshold, latest=latest).tolist()
        summary = evidence_summary(calibration, indices)
        unsupported = sum(index >= 0 and not case['eligible'][index]
                          for index, case in zip(indices, calibration, strict=True))
        return summary['exact'] - 2 * unsupported - summary['stale_selected'], summary['exact'], threshold

    cutoffs = {name: max(thresholds, key=lambda p: choose(p, latest=name == 'versioned'))
               for name in ('score_first', 'versioned')}
    output = args.output / 'evidence-head.pt'
    atomic_save({'format': 'spora-draft-evidence-v1', 'weights': selector.state_dict(), 'cutoffs': cutoffs,
                 'sources': sources, 'individual_sha256': identity, 'feature_depth': 23}, output)
    restored = torch.load(output, weights_only=True, map_location='cpu')
    reloaded = DraftEvidenceSelector(2 * width).eval().requires_grad_(False)
    reloaded.load_state_dict(restored['weights'], strict=True)
    results = {}
    for key in ('calibration', 'held'):
        cases, data = groups[key], features[key]
        logits = selector(*data[:2])
        if not torch.equal(logits, reloaded(*data[:2])):
            raise ValueError('Selector logits changed after reload')
        actions = all_operations(policy, data, record['cutoffs'])
        choices = {'latest_user': [3] * len(cases), 'oracle': [case['active'] for case in cases]}
        choices.update({name: select_evidence(logits, p, latest=name == 'versioned').tolist()
                        for name, p in cutoffs.items()})
        results[key] = {arm: evaluate(cases, indices, actions) for arm, indices in choices.items()}
        for arm, evaluation in results[key].items():
            print(key, arm, evaluation['evidence'], evaluation['transactions'], flush=True)

    if identity != frozen_digest(runtime.organism, runtime.state) or any(digest(Path(k)) != v for k, v in sources.items()):
        raise ValueError('An experiment input changed during execution')
    store_json(args.output / 'result.json', {'groups': {key: len(cases) for key, cases in groups.items()},
               'results': results, 'cutoffs': cutoffs, 'loss': loss, 'weights_sha256': digest(output),
               'sources': sources, 'individual_sha256': identity, 'seconds': perf_counter() - started,
               'peak_cuda_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ('checkpoint', 'layer22', 'antecedent', 'output'):
        cli.add_argument(field, type=Path)
    main(cli.parse_args())
