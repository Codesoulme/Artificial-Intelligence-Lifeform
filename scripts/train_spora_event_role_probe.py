"""Fit an isolated character span head on a small, grouped FewFC development pilot."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from scripts.spora_version_chat import FrozenTurnFeatures, base, local_model
from spora.language_training import atomic_save
from spora.research_event_roles import EventRoleSpanHead, decode_role_spans, fit_event_role_head


def file_hash(path):
    digest = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows(path, max_chars):
    rows = []
    counts = Counter()
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            text = row['content']
            if not text or len(text) > max_chars or '\ufffd' in text:
                counts['excluded_length_or_replacement'] += 1
                continue
            spans = []
            for event in row['events']:
                for item in event['mentions']:
                    begin, end = item['span']
                    if not 0 <= begin < end <= len(text) or text[begin:end] != item['word']:
                        raise ValueError('Invalid original character span')
                    spans.append((item['role'], begin, end))
            spans = sorted(set(spans))
            # A single BIO sequence per role cannot represent overlapping spans of that role.
            if any(a[0] == b[0] and a[1] < b[2] and b[1] < a[2]
                   for index, a in enumerate(spans) for b in spans[index + 1:]):
                counts['excluded_overlapping_same_role'] += 1
                continue
            rows.append({'id': row['id'], 'text': text, 'spans': spans,
                         'event_count': len(row['events'])})
    return rows, counts


def targets_for(rows, roles, width):
    labels = torch.full((len(rows), width, len(roles)), -100, dtype=torch.long)
    lookup = {role: index for index, role in enumerate(roles)}
    for index, row in enumerate(rows):
        labels[index, :len(row['text'])] = 0
        for role, start, end in row['spans']:
            if role in lookup:
                labels[index, start, lookup[role]] = 1
                labels[index, start + 1:end, lookup[role]] = 2
    return labels


def within_token_positions(tokenizer, rows, width):
    """Character features use the same last-covering-token rule as FrozenTurnFeatures."""
    positions = torch.zeros(len(rows), width, 4)
    for row_index, row in enumerate(rows):
        text = row['text']
        offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
        covered = [False] * len(text)
        for start, end in offsets:
            if not 0 <= start <= end <= len(text):
                raise ValueError('Tokenizer returned an invalid offset')
            length = end - start
            for index in range(start, end):
                positions[row_index, index] = torch.tensor([float(index == start), float(index == end - 1),
                    (index - start) / max(1, length - 1), min(length, 16) / 16])
                covered[index] = True
        if not all(covered):
            raise ValueError('Tokenizer did not cover every original character')
    return positions


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    protected_paths = [args.source, args.checkpoint, *(d / name for d in args.layers
                                                       for name in ('attention.pt', 'comparison.json'))]
    protected = {str(path): file_hash(path) for path in protected_paths}
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rows, excluded = load_rows(args.source, args.max_chars)
    # Stable text hashing keeps exact duplicate sentences in the same partition.
    train = [row for row in rows if int(sha256(row['text'].encode('utf-8')).hexdigest()[:8], 16) % 5 != 0]
    dev = [row for row in rows if int(sha256(row['text'].encode('utf-8')).hexdigest()[:8], 16) % 5 == 0]
    train, dev = train[:args.train_rows], dev[:args.dev_rows]
    if len(train) != args.train_rows or len(dev) != args.dev_rows:
        raise ValueError('Insufficient eligible rows for the requested pilot')
    if {row['text'] for row in train} & {row['text'] for row in dev}:
        raise RuntimeError('Duplicate text crossed the split')
    roles = sorted({role for row in train for role, _, _ in row['spans']})
    if not roles:
        raise ValueError('Training has no labeled roles')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    with local_model([args.checkpoint, *args.layers]) as model:
        extract = FrozenTurnFeatures(SimpleNamespace(base=model), tokenizer, depth=23, single_sequence=True)
        all_rows = train + dev
        hidden = extract([row['text'] for row in all_rows]).float()
    lengths = [len(row['text']) for row in all_rows]
    positions = within_token_positions(tokenizer, all_rows, hidden.shape[1]) if args.token_position else None
    head = EventRoleSpanHead(hidden.shape[-1], len(roles), position_features=4 if args.token_position else 0)
    labels = targets_for(train, roles, hidden.shape[1])
    losses = fit_event_role_head(head, hidden[:len(train)], lengths[:len(train)], labels,
                                 steps=args.steps, seed=args.seed,
                                 position=None if positions is None else positions[:len(train)])
    artifact = args.output / 'event_roles.pt'
    atomic_save(head.state_dict(), artifact)
    results = []
    aggregate = Counter()
    with torch.inference_mode():
        for i, row in enumerate(dev):
            n = lengths[len(train) + i]
            position = None if positions is None else positions[len(train) + i:len(train) + i + 1, :n]
            logits = head(hidden[len(train) + i:len(train) + i + 1, :n], [n], position)[0]
            predicted = decode_role_spans(row['text'], logits, roles)
            gold = {(role, start, end) for role, start, end in row['spans'] if role in roles}
            output = {(p['role'], p['start'], p['end']) for p in predicted}
            unseen = [(role, start, end) for role, start, end in row['spans'] if role not in roles]
            aggregate.update(gold=len(gold), predicted=len(output), correct=len(gold & output),
                             unseen_role_mentions=len(unseen), sentences=1,
                             exact=not unseen and output == gold, multi_event=row['event_count'] > 1)
            results.append(dict(id=row['id'], gold=[list(item) for item in sorted(gold)],
                                predicted=[{k: p[k] for k in ('role', 'start', 'end', 'min_token_probability')}
                                           for p in predicted], unseen=[list(item) for item in unseen]))
    if any(file_hash(Path(path)) != digest for path, digest in protected.items()):
        raise RuntimeError('An input changed during the experiment')
    (args.output / 'result.json').write_text(json.dumps(dict(source_sha256=protected, roles=roles,
        train_ids=[row['id'] for row in train], dev_ids=[row['id'] for row in dev], excluded=dict(excluded),
        steps=args.steps, seed=args.seed, token_position=args.token_position,
        loss_first=losses[0], loss_last=losses[-1], metrics=dict(aggregate),
        head_sha256=file_hash(artifact), rows=results, caveats=['experimental_sentence_level_union',
        'same_role_overlaps_excluded', 'no_event_linking', 'no_factuality', 'no_memory_write',
        'development_only_not_heldout']), ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(metrics=aggregate, roles=roles, loss_first=losses[0], loss_last=losses[-1]),
                     ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('layers', type=Path, nargs=2)
    parser.add_argument('--train-rows', type=int, default=32)
    parser.add_argument('--dev-rows', type=int, default=8)
    parser.add_argument('--max-chars', type=int, default=160)
    parser.add_argument('--steps', type=int, default=150)
    parser.add_argument('--seed', type=int, default=17461)
    parser.add_argument('--token-position', action='store_true')
    args = parser.parse_args()
    if min(args.train_rows, args.dev_rows, args.max_chars, args.steps) < 1:
        parser.error('Row counts, length and steps must be positive')
    main(args)
