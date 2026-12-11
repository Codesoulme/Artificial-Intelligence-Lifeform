"""Train and evaluate whole-candidate revision span classification."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from scripts.audit_spora_dialogue_working_state import FrozenTurnFeatures
from scripts.audit_spora_layer24_opening_window import (
    MODEL, AutoTokenizer, digest, frozen_digest, load_full_streamed, load_integrated_runtime, store_json, torch,
)
from scripts.train_spora_revision_extractor import resolve_spans, training_rows
from spora.language_training import atomic_save
from spora.research_revision_span_scorer import (
    RevisionSpanScorer, candidate_matrix, decode, span_targets,
)
from spora.research_revision_spans import RevisionSpan


_SURNAMES = '岑裴闻顾沈卓罗白韩南黎迟柳钟夏谢林阮季席陶莫商程桑左唐贺祁陆温叶祝梁'
_GIVEN = '岚舟舒棠砚宁清露谷星川月澄遥岸禾青雨见晚行溪川野安言秋景原初'
NAMES = tuple(dict.fromkeys(
    surname + given
    for surname in _SURNAMES
    for given in _GIVEN
    if surname + given not in {'祝宁', '梁舟', '闻岚'}
))
TASKS = ('挂画', '调灯', '登记', '发袋', '收表', '整理书架', '检查门窗', '收音',
         '场记', '开门', '查票', '关灯', '清洁地面', '补货', '摆放展板', '调试设备',
         '签到', '发资料', '拍照', '布置桌椅', '整理线缆', '核对名单', '分发材料',
         '维护秩序', '记录时间', '检查设备', '校对文稿', '核对字幕', '整理字幕',
         '布置会场', '布置展区')
ITEMS = ('纸鹤', '车票', '墨盒', '钥匙', '指南针', '投影仪', '雨伞', '耳机',
         '画册', '信件', '印章', '工具包', '文件夹', '水壶', '徽章', '电缆',
         '签收单', '录音笔', '储物盒', '电源线')
MEASURES = ('一本', '一支', '一个', '一把', '一盒', '一张', '一份', '一副')


def scene_key(name):
    return name.rsplit('/', 1)[0]


def split_rows(rows):
    calibration, training = [], []
    for row in rows:
        bucket = int(hashlib.sha256(scene_key(row['name']).encode()).hexdigest()[:2], 16) % 5
        (calibration if bucket == 0 else training).append(row)
    return training, calibration


def occurrences(text, value, kind):
    spans = []
    cursor = 0
    while (start := text.find(value, cursor)) >= 0:
        spans.append(RevisionSpan(kind, start, start + len(value)))
        cursor = start + len(value)
    return spans


def synthetic_rows(seed=241214):
    rng = random.Random(seed)
    rows = []
    for index in range(200):
        a, b, c = rng.sample(NAMES, 3)
        first, second, third = rng.sample(TASKS, 3)
        prefix = ('晚间活动由' if index % 2 else '')
        initial = f'{prefix}{a}负责{first}，{b}负责{second}，{c}负责{third}。'
        update = f'取消{third}。换成{a}{second}、{c}{first}。'
        spans = [*occurrences(initial, a, 'person'), *occurrences(initial, b, 'person'),
                 *occurrences(initial, c, 'person'), *occurrences(initial, first, 'task'),
                 *occurrences(initial, second, 'task'), *occurrences(initial, third, 'task'),
                 *occurrences(initial, '负责', 'trigger')]
        rows.append({'name': f'synthetic/role/{index}/0', 'text': initial, 'spans': spans})
        spans = [*occurrences(update, a, 'person'), *occurrences(update, c, 'person'),
                 *occurrences(update, first, 'task'), *occurrences(update, second, 'task'),
                 *occurrences(update, third, 'task'), *occurrences(update, '取消', 'trigger'),
                 *occurrences(update, '换成', 'trigger')]
        rows.append({'name': f'synthetic/role/{index}/1', 'text': update, 'spans': spans})

        left, right = rng.sample(NAMES, 2)
        item_a, item_b = rng.sample(ITEMS, 2)
        measure_a, measure_b = rng.sample(MEASURES, 2)
        transfer = (f'{left}把{measure_a}{item_a}借给{right}；'
                    f'{right}把{measure_b}{item_b}借给{left}。')
        spans = [*occurrences(transfer, left, 'person'), *occurrences(transfer, right, 'person'),
                 *occurrences(transfer, measure_a + item_a, 'item'),
                 *occurrences(transfer, measure_b + item_b, 'item'),
                 *occurrences(transfer, '借给', 'trigger')]
        rows.append({'name': f'synthetic/transfer/{index}/0', 'text': transfer, 'spans': spans})
        followup = f'{measure_a}{item_a}已经还给{left}，{measure_b}{item_b}仍在{left}那里。'
        spans = [*occurrences(followup, left, 'person'),
                 *occurrences(followup, measure_a + item_a, 'item'),
                 *occurrences(followup, measure_b + item_b, 'item'),
                 *occurrences(followup, '还给', 'trigger')]
        rows.append({'name': f'synthetic/transfer/{index}/1', 'text': followup, 'spans': spans})
    return rows


def prepare(rows, extractor):
    batches = []
    for row in rows:
        hidden = extractor([row['text']])[0].float()[:len(row['text'])].half()
        batches.append({'name': row['name'], 'text': row['text'], 'spans': row['spans'], 'hidden': hidden})
    return batches


def fingerprint(rows, checkpoint):
    digest = hashlib.sha256()
    digest.update(checkpoint.encode())
    for row in rows:
        digest.update(row['name'].encode())
        digest.update(b'\0')
        digest.update(row['text'].encode())
        digest.update(b'\0')
    return digest.hexdigest()


def capture_or_load(rows, tokenizer, checkpoint, checkpoint_digest, cache):
    expected = fingerprint(rows, checkpoint_digest)
    if cache.exists():
        saved = torch.load(cache, map_location='cpu', weights_only=True)
        if (saved.get('fingerprint') != expected or len(saved.get('rows', ())) != len(rows)
                or any(saved_row['name'] != row['name'] or saved_row['text'] != row['text']
                       for saved_row, row in zip(saved['rows'], rows, strict=True))):
            raise ValueError('The hidden-state cache does not match the current dataset and checkpoint')
        for row, saved_row in zip(rows, saved['rows'], strict=True):
            row['hidden'] = saved_row['hidden']
        return saved['individual_sha256']

    base = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism, runtime.state)
    extractor = FrozenTurnFeatures(decoder, tokenizer, depth=28, single_sequence=True)
    for target, prepared in zip(rows, prepare(rows, extractor), strict=True):
        target['hidden'] = prepared['hidden']
    cache.parent.mkdir(parents=True, exist_ok=True)
    atomic_save({'fingerprint': expected, 'individual_sha256': identity,
                 'rows': [{'name': row['name'], 'text': row['text'], 'hidden': row['hidden']} for row in rows]},
                cache)
    return identity


def candidate_batch(rows):
    features, valid, target, candidates = [], [], [], []
    for row in rows:
        values, positions = candidate_matrix(row['hidden'], row['text'])
        features.append(values.float())
        valid.append(torch.ones(len(positions), dtype=torch.bool))
        target.append(span_targets(row['text'], row['spans'], positions))
        candidates.append(positions)
    return (pad_sequence(features, batch_first=True), pad_sequence(valid, batch_first=True),
            pad_sequence(target, batch_first=True, padding_value=-100), candidates)


def fit(rows, width, path, *, steps, learning_rate):
    torch.manual_seed(241213)
    sample_features, _, _, _ = candidate_batch(rows[:1])
    feature_width = sample_features.shape[-1]
    model = RevisionSpanScorer(feature_width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.03)
    generator = torch.Generator().manual_seed(241213)
    span_counts = Counter(span.kind for row in rows for span in row['spans'])
    weights = torch.tensor([.2, *[
        1. / max(1, span_counts[kind]) ** .5 for kind in ('person', 'task', 'item', 'trigger')
    ]])
    for step in range(steps):
        batch = torch.randint(len(rows), (min(8, len(rows)),), generator=generator)
        features, valid, target, _ = candidate_batch([rows[index] for index in batch.tolist()])
        logits = model(features, valid)
        loss = F.cross_entropy(logits.flatten(0, 1), target.flatten(), weight=weights, ignore_index=-100)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % 100 == 0:
            print({'step': step + 1, 'loss': float(loss.detach())}, flush=True)
    atomic_save(model.state_dict(), path)
    restored = RevisionSpanScorer(feature_width)
    restored.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    with torch.inference_mode():
        for begin in range(0, len(rows), 8):
            features, valid, _, _ = candidate_batch(rows[begin:begin + 8])
            if not torch.equal(restored(features, valid), model(features, valid)):
                raise ValueError('Reload changed candidate scores')
    return restored


def scored_rows(model, rows):
    output = []
    with torch.inference_mode():
        for row in rows:
            features, candidates = candidate_matrix(row['hidden'], row['text'])
            scores = model(features.unsqueeze(0).float(), torch.ones(1, len(candidates), dtype=torch.bool))[0]
            output.append(({'candidates': candidates}, scores))
    return output


def choose_threshold(model, calibration, text_rows):
    rows = scored_rows(model, calibration)
    thresholds = []
    for kind_index, kind in enumerate(('person', 'task', 'item', 'trigger')):
        expected = {(span.start, span.end) for row in text_rows for span in row['spans'] if span.kind == kind}
        attempts = []
        for threshold in (0.01, 0.03, 0.05, .08, .1, .15, .2, .25, .3, .4, .5, .6):
            actual = set()
            for row, scores in rows:
                probabilities = scores.softmax(-1)
                chosen = probabilities[:, 1:].argmax(-1) == kind_index
                keep = chosen & (probabilities[:, kind_index + 1] >= threshold)
                for index in keep.nonzero().flatten().tolist():
                    candidate = row['candidates'][index]
                    actual.add((candidate.start, candidate.start + candidate.length))
            correct = len(expected & actual)
            f1 = 2 * correct / max(1, len(expected) + len(actual))
            attempts.append((f1, -len(actual - expected), threshold))
        thresholds.append(max(attempts)[2])
    details = evaluate(rows, text_rows, thresholds)
    return tuple(thresholds), details


def evaluate(scored, text_rows, threshold):
    counts = Counter()
    details = []
    for (row, scores), text_row in zip(scored, text_rows, strict=True):
        predictions = decode(scores, row['candidates'], text_row['text'], threshold)
        proposed = {(kind, candidate.start, candidate.start + candidate.length) for kind, candidate in predictions}
        gold = {(span.kind, span.start, span.end) for span in text_row['spans']}
        for kind in ('person', 'task', 'item', 'trigger'):
            expected = {(start, end) for category, start, end in gold if category == kind}
            actual = {(start, end) for category, start, end in proposed if category == kind}
            counts.update({f'{kind}_expected': len(expected), f'{kind}_correct': len(expected & actual),
                           f'{kind}_extra': len(actual - expected)})
        details.append({'name': text_row['name'], 'text': text_row['text'],
                        'gold': [(span.kind, text_row['text'][span.start:span.end]) for span in text_row['spans']],
                        'predicted': [(kind, text_row['text'][candidate.start:candidate.start + candidate.length])
                                      for kind, candidate in predictions], 'exact': gold == proposed})
    expected = sum(counts[f'{kind}_expected'] for kind in ('person', 'task', 'item', 'trigger'))
    correct = sum(counts[f'{kind}_correct'] for kind in ('person', 'task', 'item', 'trigger'))
    extra = sum(counts[f'{kind}_extra'] for kind in ('person', 'task', 'item', 'trigger'))
    return {'rows': len(text_rows), 'exact_rows': sum(row['exact'] for row in details),
            'expected_spans': expected, 'correct_spans': correct, 'extra_spans': extra,
            'span_precision': correct / max(1, correct + extra),
            'span_recall': correct / max(1, expected), 'counts': counts, 'details': details}


def main(args):
    started = perf_counter()
    train_rows = [*training_rows((args.roles, args.revisions)), *synthetic_rows()]
    train_rows, calibration_rows = split_rows(train_rows)
    test_rows = resolve_spans(json.loads(args.test.read_text(encoding='utf-8')))
    sources = {path: digest(path) for path in (
        args.checkpoint, args.roles, args.revisions, args.test,
        *(MODEL / name for name in ('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json')),
        Path(__file__), Path(__file__).parents[1] / 'spora/research_revision_span_scorer.py',
        Path(__file__).with_name('train_spora_revision_extractor.py'),
    )}
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    all_rows = [*train_rows, *calibration_rows, *test_rows]
    identity = capture_or_load(all_rows, tokenizer, args.checkpoint, sources[args.checkpoint], args.cache)
    train_data = all_rows[:len(train_rows)]
    calibration_data = all_rows[len(train_rows):len(train_rows) + len(calibration_rows)]
    test_data = all_rows[len(train_rows) + len(calibration_rows):]
    model = fit(train_data, train_data[0]['hidden'].shape[-1], args.output / 'spans.pt',
                steps=args.steps, learning_rate=args.learning_rate)
    threshold, calibration = choose_threshold(model, calibration_data, calibration_rows)
    test = evaluate(scored_rows(model, test_data), test_rows, threshold)
    report = {'training_rows': len(train_rows), 'calibration_rows': len(calibration_rows),
              'threshold': threshold, 'calibration': calibration, 'test': test,
              'individual_sha256': identity}
    if any(digest(path) != value for path, value in sources.items()):
        raise ValueError('An input changed')
    store_json(args.output / 'result.json', {
        **report, 'sources': {str(path): value for path, value in sources.items()},
        'seconds': perf_counter() - started, 'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
    })
    print({'threshold': threshold, 'test': {key: test[key] for key in
          ('rows', 'exact_rows', 'correct_spans', 'extra_spans', 'span_precision', 'span_recall')}}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('roles', type=Path)
    parser.add_argument('revisions', type=Path)
    parser.add_argument('test', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--depth', type=int, default=28)
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--learning-rate', type=float, default=.002)
    parser.add_argument('--cache', type=Path, default=Path('runs/research/spora-revision-hidden-v1.pt'))
    options = parser.parse_args()
    main(options)
