"""Train address-conditioned write decisions and spans on frozen SPORA states."""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import time

from torch import nn
from torch.nn import functional as F

from audit_awake_open_vocab_history import SEED, SLOTS
from audit_spora_open_vocab_natural_write import CASES, CATALOG, replay
from deepseek_output_aligned_memory import sha, torch, write
from spora.language_training import atomic_save
from spora.research_open_vocab_journal import JournalOpenVocabularyStore
from spora.research_open_vocab_store import FIELD_NAMES
from spora_natural_write_pairs import PEOPLE, SCENES, VALUES, WriteCase, contrast_cases
from spora_open_vocab_live import open_live


TRAIN_SEED = 82671
ACTIONS = ('skip', 'ask', 'write')
SPAN_LIMIT = 12


def prior_cases():
    return [WriteCase(family, turns, tuple(CATALOG),
                      None if (family, action) in {('近名', 'skip'), ('代词', 'ask')} else probe[:2],
                      action, probe[2]) for family, turns, action, probe in CASES]


class NaturalWriteHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.states = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64), nn.GELU())
        self.decision = nn.Linear(64, 4)
        self.span_query = nn.Linear(64, 64)
        self.span_keys = nn.Linear(width, 64)

    def forward(self, hidden, end):
        context = self.states(hidden[torch.arange(len(end), device=end.device), end])
        span_keys = self.span_keys(F.normalize(hidden, dim=-1) * hidden.size(-1) ** .5)
        return self.readout(context, span_keys)

    def readout(self, context, span_keys):
        decision = self.decision(context)
        num_rows = context.size(0)
        queries = self.span_query(context).reshape(num_rows, 2, 32)
        starts, stops = span_keys.chunk(2, dim=-1)
        start = (starts * queries[:, :1]).sum(-1)
        stop = (stops * queries[:, 1:]).sum(-1)
        spans = start[:, :, None] + stop[:, None, :]
        return decision[:, 0], decision[:, 1:], spans


@dataclass
class Corpus:
    cases: list
    indices: list
    addresses: list
    rendered: list
    hidden: torch.Tensor
    condition: torch.Tensor
    turns: torch.Tensor
    offsets: torch.Tensor
    bound: torch.Tensor
    actions: torch.Tensor
    spans: torch.Tensor


def text_and_ranges(case, address, tokenizer):
    name, field = address
    header = f'候选登记事项：{name}的{field}\n对话：\n'
    question = header + '\n'.join(case.turns) + '\n记录判断：'
    text = tokenizer.apply_chat_template([dict(role='user', content=question)], tokenize=False)
    cursor = text.index(question) + len(header)
    ranges = []
    for turn in case.turns:
        _, delimiter, body = turn.partition('：')
        if not delimiter:
            raise ValueError('Expected a dialogue role')
        ranges.append((cursor + len(turn) - len(body), cursor + len(turn)))
        cursor += len(turn) + 1
    return text, ranges


def exact_span(text, offsets, turns, value, encoded_width):
    if not value:
        return -1
    for turn in turns.unique().tolist():
        if turn < 0:
            continue
        tokens = (turns == turn).nonzero().flatten().tolist()
        for start in tokens:
            left = int(offsets[start, 0])
            if not text.startswith(value, left):
                continue
            right = left + len(value)
            for end in tokens:
                if 0 <= end - start < SPAN_LIMIT and offsets[end, 1] == right:
                    return start * encoded_width + end
    return -1


@torch.no_grad()
def encode(model, tokenizer, cases, split, *, span_only=False):
    case_indices, addresses, rendered, ranges, bound, actions, values = [], [], [], [], [], [], []
    for index, case in enumerate(cases):
        for address in case.catalog:
            text, source = text_and_ranges(case, address, tokenizer)
            matching = address == case.target
            case_indices.append(index)
            addresses.append(address)
            rendered.append(text)
            ranges.append(source)
            bound.append(float(matching))
            action = case.action if matching or (case.target is None and case.action == 'ask') else 'skip'
            actions.append(ACTIONS.index(action))
            values.append(case.value if matching and (span_only or case.action == 'write') else None)
    encoded = tokenizer(rendered, padding=True, return_tensors='pt', return_offsets_mapping=True,
                        add_special_tokens=False)
    offsets = encoded.pop('offset_mapping')
    condition = encoded['attention_mask'].sum(1) - 1
    owner = torch.full(offsets.shape[:2], -1, dtype=torch.long)
    spans = []
    for i, (text, turns, value) in enumerate(zip(rendered, ranges, values, strict=True)):
        left, right = offsets[i].unbind(1)
        for turn, (start, end) in enumerate(turns):
            owner[i, (left >= start) & (right <= end) & (left < right)] = turn
        target_tokens = owner[i]
        if span_only:
            target_tokens = target_tokens.masked_fill(target_tokens != len(turns) - 1, -1)
        spans.append(exact_span(text, offsets[i], target_tokens, value, owner.size(1)))
    order = condition.argsort(stable=True) if span_only else torch.arange(len(rendered))
    hidden = None
    for start in range(0, len(rendered), 8):
        indices = order[start:start + 8]
        width = int(condition[indices].max()) + 1 if span_only else owner.size(1)
        inputs = {key: value[indices, :width].to(model.device) for key, value in encoded.items()}
        result = model.model(**inputs, use_cache=False).last_hidden_state
        if hidden is None:
            hidden = torch.zeros((len(rendered), owner.size(1), result.size(-1)), dtype=result.dtype)
        hidden[indices, :width] = result.cpu()
        if (start // 8 + 1) % 12 == 0 or start + 8 >= len(rendered):
            print(f'Encoded {split} {min(start + 8, len(rendered))}/{len(rendered)}', flush=True)
    return Corpus(cases, case_indices, addresses, rendered, hidden, condition, owner, offsets,
                  torch.tensor(bound), torch.tensor(actions), torch.tensor(spans))


def predictions(head, corpus, indices):
    device = next(head.parameters()).device
    hidden = corpus.hidden[indices].to(device=device, dtype=torch.float32)
    owners = corpus.turns[indices].to(device)
    bound, action, spans = head(hidden, corpus.condition[indices].to(device))
    return bound, action, mask_spans(spans, owners)


def mask_spans(spans, owners):
    device = owners.device
    positions = torch.arange(owners.size(1), device=device)
    length = positions[None, :] - positions[:, None]
    valid = ((length >= 0) & (length < SPAN_LIMIT) & (owners[:, :, None] == owners[:, None, :])
             & (owners[:, :, None] >= 0))
    return spans.masked_fill(~valid, float('-inf')).flatten(1)


def train(head, corpus, *, predict=predictions):
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002)
    order = torch.Generator().manual_seed(TRAIN_SEED)
    device = next(head.parameters()).device
    history = []
    if not corpus.spans.ge(0).any():
        raise ValueError('No token-aligned training values')
    for epoch in range(10):
        losses = []
        for indices in torch.randperm(len(corpus.indices), generator=order).split(24):
            bound, action, spans = predict(head, corpus, indices)
            binding_loss = F.binary_cross_entropy_with_logits(bound, corpus.bound[indices].to(device))
            intent_loss = F.cross_entropy(action, corpus.actions[indices].to(device))
            span_targets = corpus.spans[indices].to(device)
            supported = span_targets >= 0
            loss = binding_loss + intent_loss
            if supported.any():
                loss = loss + F.cross_entropy(spans[supported], span_targets[supported])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(sum(losses) / len(losses))
        print(f'Epoch {epoch + 1}/10 mean loss {history[-1]:.3f}', flush=True)
    return history


@torch.no_grad()
def score(head, corpus, *, predict=predictions):
    groups = [[] for _ in corpus.cases]
    for indices in torch.arange(len(corpus.indices)).split(24):
        bound, actions, spans = predict(head, corpus, indices)
        batch = zip(indices.tolist(), bound.sigmoid().tolist(), actions.softmax(1).tolist(),
                    spans.argmax(1).tolist(), strict=True)
        for i, affinity, intent, span in batch:
            start, end = divmod(span, corpus.offsets.size(1))
            left, right = int(corpus.offsets[i, start, 0]), int(corpus.offsets[i, end, 1])
            value = corpus.rendered[i][left:right]
            groups[corpus.indices[i]].append(dict(address=corpus.addresses[i], value=value, affinity=affinity,
                                                  source_turn=int(corpus.turns[i, start]),
                                                  intent=intent, score=affinity * intent[2]))
    return groups


def decide(rows, cutoff):
    winner = max(rows, key=lambda row: row['score'])
    if winner['score'] >= cutoff and winner['value']:
        return 'write', (*winner['address'], winner['value'])
    return ('ask' if max(row['intent'][1] for row in rows) >= .5 else 'skip'), None


def expected(case):
    return (*case.target, case.value) if case.action == 'write' else None


def cutoff_from_calibration(cases, groups):
    def quality(cutoff):
        actual = [decide(rows, cutoff)[1] for rows in groups]
        gold = [expected(case) for case in cases]
        correct = sum(prediction == target and target is not None for prediction, target in zip(actual, gold))
        wrong = sum(prediction is not None and prediction != target for prediction, target in zip(actual, gold))
        return 2 * correct - 3 * wrong, correct, -wrong, cutoff

    cutoffs = [0., 1., *(max(row['score'] for row in group) for group in groups)]
    return max(cutoffs, key=quality)


def evaluate(cases, groups, cutoff, store=None, tokenizer=None):
    counters = Counter()
    details = []
    for case, rows in zip(cases, groups, strict=True):
        action, candidate = decide(rows, cutoff)
        gold = expected(case)
        counters['cases'] += 1
        counters['should_write'] += gold is not None
        counters['should_ask'] += case.action == 'ask'
        counters['asked_correctly'] += action == case.action == 'ask'
        counters['extra_asks'] += action == 'ask' and case.action != 'ask'
        if gold is not None:
            fixed_address = next(row for row in rows if row['address'] == case.target)
            counters['value_given_address'] += fixed_address['value'] == case.value
            counters['intended_write_given_address'] += fixed_address['intent'][2] == max(fixed_address['intent'])
            counters['address_top_for_write'] += max(rows, key=lambda row: row['affinity'])['address'] == case.target
        if candidate is not None:
            counters['correct_proposals' if candidate == gold else 'wrong_proposals'] += 1
        else:
            counters['missing_proposals'] += gold is not None
        outcome = None
        if store is not None and candidate is not None:
            outcome = replay(store, tokenizer, candidate)
            if outcome['changed']:
                counters['correct_commits' if candidate == gold else 'wrong_commits'] += 1
            else:
                same_value = outcome.get('status') == 'unchanged'
                counters['correct_noops' if candidate == gold and same_value else 'other_uncommitted'] += 1
        details.append(dict(family=case.family, turns=case.turns, gold=gold, expected=case.action,
                            action=action, candidate=candidate, outcome=outcome, scores=rows))
    return dict(counters), details


def isolated_replay(output, split, live, cases, groups, cutoff):
    parent = live.store
    store = JournalOpenVocabularyStore(output / f'{split}.sqlite3', parent.organism, parent.vocab,
                                      parent.sources, SEED).create(SLOTS)
    addresses = dict.fromkeys(address for case in cases for address in case.catalog)
    for name, field in addresses:
        store.register(name, FIELD_NAMES[field])
        if split == 'prior' and CATALOG[name, field] is not None:
            replay(store, live.dialogue.tokenizer, (name, field, CATALOG[name, field]))
    result = evaluate(cases, groups, cutoff, store, live.dialogue.tokenizer)
    initial = (store.revision, dict(store.digests), sha(store.path))
    store.reload()
    if (store.revision, store.digests, sha(store.path)) != initial:
        raise ValueError('Replay changed the journal state')
    return result


def main(output):
    started = time.perf_counter()
    cases = {split: contrast_cases(split) for split in SCENES}
    cases['prior'] = prior_cases()
    names = [set(group) for group in PEOPLE.values()]
    values = [{value for field in group for value in field} for group in VALUES.values()]
    for split_sets in (names, values):
        if sum(map(len, split_sets)) != len(set.union(*split_sets)):
            raise ValueError('Split leakage')
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(TRAIN_SEED)
    live = open_live(output / 'empty.sqlite3', init=True, journal=True)
    model, tokenizer = live.dialogue.decoder.base, live.dialogue.tokenizer
    tokenizer.padding_side = 'right'
    corpora = {split: encode(model, tokenizer, rows, split) for split, rows in cases.items()}
    head = NaturalWriteHead(model.config.hidden_size).to(model.device)
    history = train(head, corpora['train'])
    scores = {split: score(head.eval(), corpus) for split, corpus in corpora.items()}
    cutoff = cutoff_from_calibration(cases['calibration'], scores['calibration'])
    checkpoint = output / 'head.pt'
    atomic_save(dict(width=model.config.hidden_size, state={key: value.detach().cpu()
                                                           for key, value in head.state_dict().items()},
                     sources=live.store.sources, cutoff=cutoff, seed=TRAIN_SEED), checkpoint)
    stored = torch.load(checkpoint, map_location='cpu', weights_only=True)
    head.load_state_dict(stored['state'], strict=True)
    for split in ('held', 'prior'):
        if score(head, corpora[split]) != scores[split]:
            raise ValueError('Reload changed predictions')
    summary, rows = {}, {}
    for split in cases:
        if split in ('held', 'prior'):
            summary[split], rows[split] = isolated_replay(output, split, live, cases[split], scores[split], cutoff)
        else:
            summary[split], rows[split] = evaluate(cases[split], scores[split], cutoff)
        summary[split]['token_aligned_gold_spans'] = int(corpora[split].spans.ge(0).sum())
    write(output / 'result.json', dict(summary=summary, rows=rows, cutoff=cutoff, loss=history,
                                       checkpoint_sha256=sha(checkpoint), sources=live.store.sources,
                                       seconds=time.perf_counter() - started))
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
