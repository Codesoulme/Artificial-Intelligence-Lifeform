"""Measure model selection over the journal's actual session-local active options."""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import time

from torch import nn
from torch.nn import functional as F

from audit_awake_open_vocab_history import token_ids
from audit_spora_bound_write import HEAD_SEED, choose, make_journal, threshold, verified_reopen
from audit_spora_cross_turn_link import Target, candidate_states, encode_shared, literal_positions
from audit_spora_write_evidence import user_clauses
from deepseek_output_aligned_memory import sha, torch, write
from spora.language_training import atomic_save
from spora.research_event_link import EventLinkHead
from spora.research_open_vocab_offers import OpenVocabularyOffers
from spora.research_open_vocab_store import FIELD_NAMES
from spora_active_offer_examples import FRAMES, PEOPLE, VALUES, scenarios
from spora_open_vocab_live import LiveDialogue, open_live
from train_spora_open_vocab_natural_write import expected


def stage_options(live, scenario):
    live.offers = OpenVocabularyOffers(live.store)
    tokenizer = live.dialogue.tokenizer
    grouped = {}
    for name, field, value in scenario.member.candidates:
        grouped.setdefault((name, field), []).append(value)
    labels = {}
    for group, ((name, field), values) in enumerate(grouped.items()):
        handle = live.propose_offer_options(name, FIELD_NAMES[field], values, turn=1,
                                           valid_through=2 if group in scenario.expired else 5)
        for index, value in enumerate(values):
            labels[handle, index] = name, field, value
    for group, handle in enumerate(sorted({handle for handle, _ in labels}, key=lambda h: h.number)):
        if group in scenario.withdrawn:
            if live.offers.withdraw(handle, scope=handle.scope, turn=2) != 'withdrawn':
                raise ValueError('Scenario did not withdraw its stated offer')
    snapshot = live.active_offer_options(turn=3)
    facts = tuple(labels[row.proposal, row.option] for row in snapshot)
    if any(row.tokens != tuple(token_ids(tokenizer, fact[2])) for row, fact in zip(snapshot, facts, strict=True)):
        raise ValueError('Active option does not match the staged value')
    return snapshot, facts


def source_target(case):
    if case.action != 'write':
        return Target()
    source, = list(literal_positions(case.turns[0].partition('：')[2], case.value))
    clause = user_clauses(case)[0]
    return Target((0, *source), (len(case.turns) - 1, *clause.span()))


@dataclass
class DecisionData:
    candidate: object
    choice_layout: torch.Tensor
    context: torch.Tensor
    user: torch.Tensor
    sizes: torch.Tensor
    acts: torch.Tensor
    options: list


def features(live, group, label):
    cases = [item.member.case for item in group]
    model, tokenizer = live.dialogue.decoder.base, live.dialogue.tokenizer
    shared = encode_shared(model, tokenizer, cases, label)
    layout, options = [], []
    for item in group:
        entries, facts = stage_options(live, item)
        expected_option = expected(item.member.case)
        if expected_option is not None and expected_option not in facts:
            raise ValueError('Reference expects an expired or withdrawn option')
        options.append(facts)
        handles = list(dict.fromkeys(row.proposal for row in entries))
        sizes = Counter(row.proposal for row in entries)
        for i, row in enumerate(entries):
            group_index = handles.index(row.proposal)
            layout.append((i / max(1, len(entries) - 1), row.option / max(1, sizes[row.proposal] - 1),
                           group_index / max(1, len(handles) - 1), sizes[row.proposal] / 3,
                           float(group_index == len(handles) - 1)))
    user = torch.stack([shared.span(i, len(case.turns) - 1, 0, len(case.turns[-1].partition('：')[2]))
                        for i, case in enumerate(cases)])
    candidate = candidate_states(model, tokenizer, shared, cases, options, [source_target(case) for case in cases])
    acts = torch.tensor([2 if case.action == 'write' else int(case.action == 'ask') for case in cases])
    return DecisionData(candidate, torch.tensor(layout), shared.context, user,
                        torch.tensor([len(row) for row in options]), acts, options)


class ActiveOfferModel(nn.Module):
    def __init__(self, width, *, factored):
        super().__init__()
        self.factored = factored
        self.candidates = EventLinkHead(width, linked=False)
        self.position = nn.Linear(5, 32)
        self.choice_query = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32))
        if factored:
            self.act = nn.Sequential(nn.LayerNorm(width * 2 + 1), nn.Linear(width * 2 + 1, 64),
                                     nn.GELU(), nn.Linear(64, 3))

    def pair_scores(self, inputs, layout):
        logits, _, _ = self.candidates(*inputs)
        compatibility = (self.position(layout) * self.choice_query(inputs[0])).sum(-1) / 32 ** .5
        return torch.cat((logits[:, :2], logits[:, 2:] + compatibility.unsqueeze(-1)), dim=1)


def candidate_scores(head, data, rows):
    device = next(head.parameters()).device
    inputs = [column[rows].to(device=device, dtype=torch.bool if column.dtype == torch.bool else torch.float32)
              for column in data.candidate.inputs]
    return head.pair_scores(inputs, data.choice_layout[rows].to(device))


def act_scores(head, data, groups):
    device = next(head.parameters()).device
    return head.act(torch.cat((data.context[groups].float(), data.user[groups].float(),
                              data.sizes[groups, None].float() / 3), dim=-1).to(device))


def train(head, data):
    device = next(head.parameters()).device
    opt = torch.optim.AdamW(head.parameters(), lr=.001)
    random = torch.Generator().manual_seed(HEAD_SEED)
    weights = data.candidate.labels.bincount(minlength=3).clamp_min(1).float().rsqrt().to(device)
    act_weights = data.acts.bincount(minlength=3).clamp_min(1).float().rsqrt().to(device)
    history = []
    for _ in range(16):
        losses = []
        for groups in torch.randperm(len(data.acts), generator=random).split(12):
            rows = torch.isin(data.candidate.owners, groups).nonzero().flatten()
            if not head.factored and not len(rows):
                continue
            labels = data.candidate.labels[rows].to(device)
            owner = data.candidate.owners[rows].to(device)
            logits = candidate_scores(head, data, rows) if len(rows) else None
            if head.factored:
                loss = F.cross_entropy(act_scores(head, data, groups), data.acts[groups].to(device), weight=act_weights)
                if logits is not None and labels.eq(2).any():
                    same_episode = owner[:, None] == owner[None]
                    rank = logits[:, 2]
                    positive = labels == 2
                    normalization = rank[None].expand(len(rows), -1).masked_fill(~same_episode, float('-inf')).logsumexp(-1)
                    loss = loss + (normalization[positive] - rank[positive]).mean()
            else:
                loss = F.cross_entropy(logits, labels, weight=weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
        history.append(sum(losses) / len(losses))
    return history


@torch.no_grad()
def predict(head, data):
    groups = [[] for _ in data.options]
    for rows in torch.arange(len(data.candidate.owners)).split(64):
        logits = candidate_scores(head.eval(), data, rows)
        predictions = logits[:, 2].tolist() if head.factored else logits.softmax(-1).tolist()
        for owner, prediction in zip(data.candidate.owners[rows].tolist(), predictions, strict=True):
            groups[owner].append(prediction)
    if not head.factored:
        return groups
    acts = act_scores(head, data, torch.arange(len(data.acts))).softmax(-1).tolist()
    return [(act, torch.tensor(rank).softmax(-1).tolist()) for act, rank in zip(acts, groups, strict=True)]


def select(choices, prediction, cutoffs, *, factored):
    if not factored:
        return choose(choices, prediction, cutoffs[0])
    act, order = prediction
    if not order or act[2] < cutoffs[0]:
        return ('ask' if act[1] >= .5 else 'hold'), None
    indices = sorted(range(len(order)), key=order.__getitem__, reverse=True)
    margin = order[indices[0]] - order[indices[1]] if len(indices) > 1 else 1.
    if margin <= cutoffs[1]:
        return 'ask', None
    return 'write', choices[indices[0]]


def evaluate(group, choices, predictions, cutoffs, *, factored):
    counts = Counter()
    pairs = {}
    decisions = []
    for item, options, prediction in zip(group, choices, predictions, strict=True):
        case = item.member.case
        gold = expected(case)
        act, value = select(options, prediction, cutoffs, factored=factored)
        counts['examples'] += 1
        counts['expected_write'] += gold is not None
        counts['correct_write'] += value is not None and value == gold
        counts['wrong_write'] += value is not None and value != gold
        counts['expected_ask'] += case.action == 'ask'
        counts['correct_ask'] += act == case.action == 'ask'
        counts['extra_ask'] += act == 'ask' and case.action != 'ask'
        if gold is not None:
            ranking = prediction[1] if factored else [row[2] for row in prediction]
            counts['top_option_when_confirmed'] += options[max(range(len(ranking)), key=ranking.__getitem__)] == gold
        good = value == gold if gold is not None else act == ('ask' if case.action == 'ask' else 'hold')
        pairs.setdefault(item.member.pair, []).append(good)
        decisions.append(dict(pair=item.member.pair, expected=case.action, target=gold, action=act, selected=value,
                              available=options, model_output=prediction))
    counts['pairs'] = len(pairs)
    counts['both_correct'] = sum(len(bits) == 2 and all(bits) for bits in pairs.values())
    return dict(counts), decisions


def calibrate(group, options, predictions, *, factored):
    if not factored:
        return (threshold([row.member.case for row in group], options, predictions), 0.)
    act_cutoffs = sorted({1.01, *(act[2] for act, _ in predictions)})
    def quality(cutoffs):
        counts, _ = evaluate(group, options, predictions, cutoffs, factored=True)
        return -counts['wrong_write'], counts['correct_write'], counts['correct_ask'], *cutoffs
    return max(((value, separation) for value in act_cutoffs for separation in (0., .05, .15, .3, .5)), key=quality)


def replay(output, live, group, decisions):
    store = make_journal(output, live, [item.member.case for item in group])
    session = LiveDialogue(live.dialogue, store)
    counts = Counter()
    for item, outcome in zip(group, decisions, strict=True):
        before = store.revision
        snapshot, choices = stage_options(session, item)
        if choices != outcome['available']:
            raise ValueError('Runtime options differed from model inputs')
        fact = outcome['selected']
        if fact is None:
            if store.revision != before:
                raise ValueError('An unconfirmed action changed storage')
            continue
        active = snapshot[choices.index(fact)]
        status, transaction = session.confirm_offer(active.proposal, scope=active.proposal.scope,
                                                    turn=3, authorized=True, option=active.option)
        outcome['transaction'] = dict(status=status, result=transaction)
        if status == 'committed':
            counts['correct_commits' if fact == outcome['target'] else 'wrong_commits'] += 1
        elif status == 'unchanged':
            counts['same_value'] += 1
        else:
            raise ValueError(f'A selected open option could not be applied: {status}')
    return dict(writes=dict(counts), journal=verified_reopen(store))


def main(output):
    started = time.perf_counter()
    groups = {split: scenarios(split) for split in FRAMES}
    for partitions in (list(map(set, PEOPLE.values())), [{v for field in fields for v in field} for fields in VALUES.values()]):
        if sum(map(len, partitions)) != len(set.union(*partitions)):
            raise ValueError('A name or value appears in more than one split')
    output.mkdir(parents=True, exist_ok=False)
    live = open_live(output / 'staging.sqlite3', init=True, journal=True)
    for name, field in dict.fromkeys(address for group in groups.values() for item in group for address in item.member.case.catalog):
        live.store.register(name, FIELD_NAMES[field])
    live._refresh()
    live.dialogue.tokenizer.padding_side = 'right'
    datasets = {split: features(live, group, split) for split, group in groups.items()}
    model = live.dialogue.decoder.base
    torch.manual_seed(HEAD_SEED)
    initial = ActiveOfferModel(model.config.hidden_size, factored=False).state_dict()
    results = {}
    for name, factored in (('independent', False), ('factored', True)):
        head = ActiveOfferModel(model.config.hidden_size, factored=factored).to(model.device)
        loaded = head.load_state_dict(initial, strict=not factored)
        if factored and (loaded.unexpected_keys or any(not key.startswith('act.') for key in loaded.missing_keys)):
            raise ValueError('Shared parameters differ between conditions')
        loss = train(head, datasets['train'])
        predictions = {split: predict(head, data) for split, data in datasets.items() if split != 'train'}
        cutoffs = calibrate(groups['calibration'], datasets['calibration'].options, predictions['calibration'], factored=factored)
        result = dict(cutoffs=cutoffs, loss=loss)
        for split in ('calibration', 'held', 'fresh'):
            data = datasets[split]
            metrics, rows = evaluate(groups[split], data.options, predictions[split], cutoffs, factored=factored)
            fixed, _ = evaluate(groups[split], data.options, predictions[split], (.5, .15), factored=factored)
            block = dict(calibrated=metrics, fixed=fixed, decisions=rows)
            if factored and split != 'calibration':
                block['runtime'] = replay(output / f'{split}-individual.sqlite3', live, groups[split], rows)
            result[split] = block
            print(name, split, metrics, flush=True)
        checkpoint = output / f'{name}.pt'
        atomic_save(dict(state={k: v.detach().cpu() for k, v in head.state_dict().items()}, factored=factored,
                         cutoffs=cutoffs, width=model.config.hidden_size, sources=live.store.sources), checkpoint)
        head.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['state'], strict=True)
        if predict(head, datasets['fresh']) != predictions['fresh']:
            raise ValueError('Restored selector changed fresh decisions')
        results[name] = {**result, 'head_sha256': sha(checkpoint)}
    write(output / 'result.json', dict(conditions=results, sources=live.store.sources,
                                       examples={split: len(group) for split, group in groups.items()},
                                       seconds=time.perf_counter() - started))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
