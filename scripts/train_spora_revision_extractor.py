"""Train and evaluate a character-level revision span extractor on frozen SPORA states."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter

from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from scripts.audit_spora_dialogue_working_state import FrozenTurnFeatures
from scripts.audit_spora_layer24_opening_window import (
    MODEL, AutoTokenizer, digest, frozen_digest, load_full_streamed, load_integrated_runtime, store_json, torch,
)
from spora.language_training import atomic_save
from spora.research_revision_spans import (
    SPAN_TYPES, RevisionSpan, RevisionSpanTagger, decode_char_labels, encode_char_labels,
)


ASSIGNMENT = re.compile(r"([\u3400-\u9fff]{2})(?:负责|管)([^，,、；;。！？!?\s]{1,8})")
TRANSFER = re.compile(r"([\u3400-\u9fff]{2})把(.{1,18}?)(?:借给|交给)([\u3400-\u9fff]{2})")
TRIGGERS = ('负责', '管', '取消', '换成', '借给', '交给', '还给', '退回', '交回', '接替')


def add_span(spans, kind, value, text, cursor):
    start = text.find(value, cursor)
    if start < 0:
        return cursor
    end = start + len(value)
    if not any(start < other.end and end > other.start for other in spans):
        spans.append(RevisionSpan(kind, start, end))
    return end


def training_spans(text, people, tasks):
    spans = []
    for task in tasks:
        if not any(trigger in task for trigger in TRIGGERS):
            add_span(spans, 'task', task, text, 0)
    for person in sorted(people, key=len, reverse=True):
        cursor = 0
        while (start := text.find(person, cursor)) >= 0:
            add_span(spans, 'person', person, text, start)
            cursor = start + len(person)
    for match in TRANSFER.finditer(text):
        add_span(spans, 'item', match.group(2), text, match.start(2))
    for trigger in TRIGGERS:
        cursor = 0
        while (start := text.find(trigger, cursor)) >= 0:
            add_span(spans, 'trigger', trigger, text, start)
            cursor = start + len(trigger)
    return sorted(spans, key=lambda span: (span.start, span.end))


def training_rows(paths):
    rows = []
    for path in paths:
        payload = json.loads(path.read_text(encoding='utf-8'))
        for scene_index, scene in enumerate(payload['training']):
            observed = [question for question, _ in scene]
            people, tasks = set(), set()
            for text in observed:
                for match in ASSIGNMENT.finditer(text):
                    people.add(match.group(1))
                    tasks.add(match.group(2))
                for match in TRANSFER.finditer(text):
                    people.update((match.group(1), match.group(3)))
            for turn_index, (question, _) in enumerate(scene):
                spans = training_spans(question, people, tasks)
                if spans:
                    rows.append({'name': f'{path.stem}/{scene_index}/{turn_index}',
                                 'text': question, 'spans': spans})
    return rows


def resolve_spans(payload):
    rows = []
    for row in payload['rows']:
        spans = []
        cursors = Counter()
        for item in row['spans']:
            kind, value = item['type'], item['text']
            cursor = cursors[kind]
            start = row['text'].find(value, cursor)
            if start < 0:
                raise ValueError(f'Missing {kind} span {value!r} in {row["name"]}')
            spans.append(RevisionSpan(kind, start, start + len(value)))
            cursors[kind] = start + len(value)
        rows.append({'name': row['name'], 'text': row['text'], 'spans': spans})
    return rows


def tensor_labels(rows, lengths, width):
    labels = []
    for row, length in zip(rows, lengths, strict=True):
        values = encode_char_labels(row['text'], row['spans'])
        if len(values) > length:
            values = values[:length]
        labels.append(torch.tensor(values + [-100] * (width - len(values))))
    return torch.stack(labels)


def fit(features, valid, labels, path, *, hidden, steps, learning_rate):
    torch.manual_seed(241212)
    model = RevisionSpanTagger(features.shape[-1], hidden)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.04)
    generator = torch.Generator().manual_seed(241212)
    frequencies = labels[labels >= 0].bincount(minlength=1 + 2 * len(SPAN_TYPES)).float().clamp_min(1)
    weights = frequencies.rsqrt()
    for step in range(steps):
        batch = torch.randint(len(features), (16,), generator=generator)
        logits = model(features[batch], valid[batch])
        loss = F.cross_entropy(logits.flatten(0, 1), labels[batch].flatten(), weight=weights, ignore_index=-100)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % 100 == 0:
            print({'step': step + 1, 'loss': float(loss.detach())}, flush=True)
    atomic_save(model.state_dict(), path)
    restored = RevisionSpanTagger(features.shape[-1], hidden)
    restored.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    with torch.inference_mode():
        if not torch.equal(restored(features, valid), model(features, valid)):
            raise ValueError('Reloaded span tagger changed its scores')
        return restored(features, valid)


def exact_score(rows, logits):
    details = []
    counts = Counter()
    for row, scores in zip(rows, logits, strict=True):
        predictions = decode_char_labels(scores.argmax(-1).tolist()[:len(row['text'])], row['text'])
        gold = {(span.kind, span.start, span.end) for span in row['spans']}
        proposed = {(span.kind, span.start, span.end) for span in predictions}
        for kind in SPAN_TYPES:
            expected = {(start, end) for category, start, end in gold if category == kind}
            actual = {(start, end) for category, start, end in proposed if category == kind}
            counts.update({f'{kind}_expected': len(expected), f'{kind}_correct': len(expected & actual),
                           f'{kind}_extra': len(actual - expected)})
        details.append({'name': row['name'], 'text': row['text'],
                        'gold': [(span.kind, row['text'][span.start:span.end]) for span in row['spans']],
                        'predicted': [(span.kind, row['text'][span.start:span.end]) for span in predictions],
                        'exact': gold == proposed})
    total_expected = sum(counts[f'{kind}_expected'] for kind in SPAN_TYPES)
    total_correct = sum(counts[f'{kind}_correct'] for kind in SPAN_TYPES)
    total_extra = sum(counts[f'{kind}_extra'] for kind in SPAN_TYPES)
    return {'rows': len(rows), 'exact_rows': sum(row['exact'] for row in details),
            'expected_spans': total_expected, 'correct_spans': total_correct, 'extra_spans': total_extra,
            'span_precision': total_correct / max(1, total_correct + total_extra),
            'span_recall': total_correct / max(1, total_expected), 'counts': counts, 'details': details}


def main(args):
    started = perf_counter()
    train = training_rows((args.roles, args.revisions))
    test = resolve_spans(json.loads(args.test.read_text(encoding='utf-8')))
    if not train or not test:
        raise ValueError('Training and test rows are required')
    sources = {path: digest(path) for path in (args.checkpoint, args.roles, args.revisions, args.test,
                                               *(MODEL / name for name in ('config.json', 'model.safetensors',
                                                                           'tokenizer.json', 'tokenizer_config.json')),
                                               Path(__file__))}
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism, runtime.state)
    extractor = FrozenTurnFeatures(decoder, tokenizer, depth=args.depth, single_sequence=True)
    rows = [*train, *test]
    vectors = [extractor([row['text']])[0].float() for row in rows]
    widths = [vector.shape[0] for vector in vectors]
    features = pad_sequence(vectors, batch_first=True)
    valid = torch.arange(features.shape[1])[None, :] < torch.tensor(widths)[:, None]
    labels = tensor_labels(rows, widths, features.shape[1])
    split = len(train)
    logits = fit(features[:split], valid[:split], labels[:split], args.output / 'spans.pt',
                 hidden=args.hidden, steps=args.steps, learning_rate=args.learning_rate)
    with torch.inference_mode():
        test_logits = RevisionSpanTagger(features.shape[-1], args.hidden)
        test_logits.load_state_dict(torch.load(args.output / 'spans.pt', map_location='cpu', weights_only=True))
        test_logits.eval()
        scores = test_logits(features[split:], valid[split:])
    report = {'training_rows': len(train), 'test': exact_score(test, scores),
              'individual_sha256': identity}
    if identity != frozen_digest(runtime.organism, runtime.state) or any(
            digest(path) != value for path, value in sources.items()):
        raise ValueError('The individual or an input changed')
    store_json(args.output / 'result.json', {
        **report, 'sources': {str(path): value for path, value in sources.items()},
        'seconds': perf_counter() - started, 'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
    })
    print(report['test'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('roles', type=Path)
    parser.add_argument('revisions', type=Path)
    parser.add_argument('test', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--depth', type=int, default=23)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--steps', type=int, default=240)
    parser.add_argument('--learning-rate', type=float, default=.004)
    options = parser.parse_args()
    if not 1 <= options.depth <= 28 or not 16 <= options.hidden <= 256 or options.steps < 1:
        parser.error('Invalid extractor training settings')
    main(options)
