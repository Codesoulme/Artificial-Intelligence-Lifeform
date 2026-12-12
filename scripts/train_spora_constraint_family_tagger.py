"""Train token-level family span tagging on authored and first-holdout edits."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
from time import perf_counter

import torch
from torch.nn import functional as F

from scripts.audit_spora_layer24_opening_window import MODEL, AutoTokenizer, digest, load_full_streamed
from spora.research_constraint_family_tagger import (
    FAMILIES,
    LABELS,
    FamilyTagger,
    decode_family_spans,
    save_family_tagger,
)
from spora.research_constraint_slot_router import split_operation_label


SEED = 94127
MARKERS = {
    'numbered': r'编号事项|编号|条数|条目|要点|事项|分点|小点',
    'max_chars': r'字数|长度|长短|字以内|个字|字',
    'forbidden': (
        r'禁用词|禁止词|不能出现的词|不要出现|禁止出现|不要使用|不要用|'
        r'不能用|禁用|避开|别用|解除禁用|那个词'
    ),
    'contains': (
        r'必须包含|必须提到|必须出现|一定要有|记得带上|记得出现|要出现|'
        r'必须写到|不要漏掉|不要忘了提到|包含|写进|写进去|务必出现'
    ),
    'ends': r'结尾|最后|收尾|末尾|以[^，。]{1,12}结束',
    'no_punctuation': r'标点符号|无标点|标点限制|标点禁令|标点',
}


def family_spans(text, family):
    if family == 'general':
        return []
    return list(re.finditer(MARKERS[family], text))


def token_labels(tokenizer, text, family):
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    spans = family_spans(text, family)
    labels = ['O'] * len(encoded['input_ids'])
    for span in spans:
        first = True
        for index, (start, end) in enumerate(encoded['offset_mapping']):
            if end <= span.start() or start >= span.end():
                continue
            labels[index] = ('B-' if first else 'I-') + family
            first = False
    return labels


def load_rows(operations, holdout_v1):
    rows = []
    for split in ('train', 'calibration', 'test'):
        for row in operations[split]:
            action, family = split_operation_label(row['label'])
            rows.append((row['text'], family))
    for row in holdout_v1['examples']:
        rows.append((row['text'], row['family']))
    return rows


def split_rows(rows):
    train, development = [], []
    for row in rows:
        bucket = int(hashlib.sha256(row[0].encode('utf-8')).hexdigest()[:8], 16) % 100
        (train if bucket < 80 else development).append(row)
    return train, development


def collate(rows, embedding, tokenizer):
    sequences, targets = [], []
    for text, family in rows:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded['input_ids']
        sequences.append(embedding[torch.tensor(ids, device=embedding.device)].detach().cpu())
        targets.append(torch.tensor(
            [LABELS.index(label) for label in token_labels(tokenizer, text, family)],
            dtype=torch.long,
        ))
    return sequences, targets


def batch_loss(model, sequences, targets, indices):
    selected = [sequences[index] for index in indices]
    labels = [targets[index] for index in indices]
    width = max(len(row) for row in selected)
    hidden = selected[0].shape[1]
    embeddings = torch.zeros((len(selected), width, hidden), dtype=torch.float32)
    mask = torch.zeros((len(selected), width), dtype=torch.bool)
    output = torch.full((len(selected), width), -100, dtype=torch.long)
    for row, (values, target) in enumerate(zip(selected, labels, strict=True)):
        embeddings[row, :len(values)] = values.float()
        mask[row, :len(values)] = True
        output[row, :len(values)] = target
    logits = model(embeddings, mask)
    return F.cross_entropy(logits.reshape(-1, len(LABELS)), output.reshape(-1), ignore_index=-100)


def predict(model, rows, embedding, tokenizer):
    model.eval()
    misses = []
    false_general = 0
    correct = 0
    for text, expected in rows:
        encoded = tokenizer(text, add_special_tokens=False)
        ids = encoded['input_ids']
        values = embedding[torch.tensor(ids, device=embedding.device)].detach().cpu()[None].float()
        mask = torch.ones(1, len(ids), dtype=torch.bool)
        tags = [
            LABELS[index]
            for index in model(values, mask)[0].argmax(-1).tolist()
        ]
        predicted_families = {family for family, _, _ in decode_family_spans(tags)}
        predicted = next(iter(predicted_families), 'general')
        if predicted == expected:
            correct += 1
        else:
            false_general += expected == 'general'
            misses.append({'text': text, 'expected': expected, 'predicted': predicted})
    return {'passed': correct, 'total': len(rows), 'general_false': false_general, 'misses': misses}


def main(args):
    started = perf_counter()
    operations = json.loads(args.operations.read_text(encoding='utf-8'))
    holdout_v1 = json.loads(args.holdout_v1.read_text(encoding='utf-8'))
    test_data = json.loads(args.test.read_text(encoding='utf-8'))
    rows = load_rows(operations, holdout_v1)
    train_rows, development_rows = split_rows(rows)
    test_rows = [(row['text'], row['family']) for row in test_data['examples']]
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    embedding = base.get_input_embeddings().weight.detach()
    train_sequences, train_targets = collate(train_rows, embedding, tokenizer)
    width = train_sequences[0].shape[1]
    model = FamilyTagger(width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.01)
    rng = random.Random(SEED)
    batch_size = min(args.batch_size, len(train_rows))
    for _ in range(args.steps):
        indices = rng.sample(range(len(train_rows)), batch_size)
        loss = batch_loss(model, train_sequences, train_targets, indices)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    model.eval().requires_grad_(False)
    development = predict(model, development_rows, embedding, tokenizer)
    test = predict(model, test_rows, embedding, tokenizer)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / 'tagger.pt'
    save_family_tagger(path, model, digest(MODEL / 'model.safetensors'))
    report = {
        'format': 'spora-constraint-family-tagger-training-v1',
        'rows': {'train': len(train_rows), 'development': len(development_rows), 'test': len(test_rows)},
        'development': development,
        'test': test,
        'tagger_sha256': digest(path),
        'seconds': perf_counter() - started,
    }
    (args.output / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({
        'development': {'passed': development['passed'], 'total': development['total']},
        'test': {'passed': test['passed'], 'total': test['total'], 'general_false': test['general_false']},
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operations', type=Path)
    parser.add_argument('holdout_v1', type=Path)
    parser.add_argument('test', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--learning-rate', type=float, default=.003)
    main(parser.parse_args())
