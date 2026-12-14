"""Train candidate-specific authorization and replay decisions in open-vocabulary journals."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from torch import nn
from torch.nn import functional as F

from audit_awake_open_vocab_history import SEED, SLOTS
from audit_spora_clause_write import natural_cases
from audit_spora_open_vocab_natural_write import replay
from deepseek_output_aligned_memory import sha, torch, write
from spora.language_training import atomic_save
from spora.research_open_vocab_journal import JournalOpenVocabularyStore
from spora.research_open_vocab_store import FIELD_NAMES
from spora_bound_write_examples import FRAMES, NAMES, WORDS, bound_cases
from spora_open_vocab_live import open_live
from train_spora_open_vocab_natural_write import NaturalWriteHead, encode, expected, score


HEAD_SEED = 91619


def candidate_sets(examples):
    return [item.candidates for item in examples]


def labels_for(examples):
    labels = []
    for item in examples:
        gold = expected(item.case)
        labels.append([2 if candidate == gold else int(item.case.action == 'ask' and
                       any(candidate[2] in turn for turn in item.case.turns)) for candidate in item.candidates])
    return torch.tensor(labels, dtype=torch.long)


@torch.no_grad()
def vectors(model, tokenizer, turns, candidates, label, *, full):
    texts, owners = [], []
    for episode, (visible, options) in enumerate(zip(turns, candidates, strict=True)):
        dialogue = '\n'.join(visible if full else visible[-1:])
        for name, field, value in options:
            question = f'对话：\n{dialogue}\n待核验的长期更新：{name}的{field}改为「{value}」。\n该项的决定：'
            texts.append(tokenizer.apply_chat_template([dict(role='user', content=question)], tokenize=False))
            owners.append(episode)
    encoded = tokenizer(texts, padding=True, return_tensors='pt', add_special_tokens=False)
    lengths = encoded['attention_mask'].sum(1)
    order = lengths.argsort(stable=True)
    features = torch.empty((len(texts), model.config.hidden_size), dtype=torch.float16)
    for start in range(0, len(order), 8):
        selected = order[start:start + 8]
        width = int(lengths[selected].max())
        inputs = {k: v[selected, :width].to(model.device) for k, v in encoded.items()}
        hidden = model.model(**inputs, use_cache=False).last_hidden_state
        final = hidden[torch.arange(len(selected), device=model.device), lengths[selected].to(model.device) - 1]
        features[selected] = final.cpu()
        if (start // 8 + 1) % 16 == 0 or start + 8 >= len(order):
            print(f'Encoded {label} {min(start + 8, len(order))}/{len(order)}', flush=True)
    return features, owners


def make_head(width):
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 96), nn.GELU(), nn.Linear(96, 3))


def train_gate(head, features, labels):
    device = next(head.parameters()).device
    examples = features.reshape(*labels.shape, features.shape[-1])
    weights = labels.flatten().bincount(minlength=3).float().clamp_min(1).rsqrt().to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001)
    generator = torch.Generator().manual_seed(HEAD_SEED)
    history = []
    for epoch in range(14):
        losses = []
        for indices in torch.randperm(len(labels), generator=generator).split(12):
            truth = labels[indices].to(device)
            logits = head(examples[indices].to(device=device, dtype=torch.float32))
            classification = F.cross_entropy(logits.flatten(0, 1), truth.flatten(), weight=weights)
            accepted = truth == 2
            margins = logits[..., 2] - logits[..., :2].logsumexp(dim=-1)
            differences = margins[:, :, None] - margins[:, None, :]
            contrasts = (accepted[:, :, None] & ~accepted[:, None, :])
            loss = classification
            if contrasts.any():
                loss = loss + .4 * F.softplus(.8 - differences[contrasts]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(sum(losses) / len(losses))
    return history


@torch.no_grad()
def candidate_scores(head, data, cases):
    features, owners = data
    device = next(head.parameters()).device
    probs = head.eval()(features.to(device=device, dtype=torch.float32)).softmax(-1).tolist()
    results = [[] for _ in cases]
    for owner, probability in zip(owners, probs, strict=True):
        results[owner].append(probability)
    return results


def choose(options, probabilities, cutoff):
    approved = [candidate for candidate, probability in zip(options, probabilities, strict=True)
                if probability[2] >= cutoff]
    if len(approved) == 1:
        return 'write', approved[0]
    if len(approved) > 1 or any(probability[1] >= .5 for probability in probabilities):
        return 'ask', None
    return 'hold', None


def threshold(cases, options, scores):
    def quality(cutoff):
        decisions = [choose(candidates, probabilities, cutoff)[1] for candidates, probabilities in zip(options, scores)]
        correct = sum(p == expected(case) and p is not None for p, case in zip(decisions, cases))
        wrong = sum(p is not None and p != expected(case) for p, case in zip(decisions, cases))
        return -wrong, correct, cutoff

    cutoffs = [1.]
    cutoffs.extend(p[2] for group in scores for p in group if 0 < p[2] < 1)
    return max(cutoffs, key=quality)


def estimate(examples, options, scores, cutoff, *, store=None, tokenizer=None):
    summary = Counter()
    matches, rows = {}, []
    for item, candidates, probabilities in zip(examples, options, scores, strict=True):
        case = item.case
        action, selected = choose(candidates, probabilities, cutoff)
        gold = expected(case)
        valid = selected == gold if case.action == 'write' else selected is None and (
            action == 'ask' if case.action == 'ask' else action == 'hold')
        matches.setdefault(item.pair, []).append(valid)
        summary['cases'] += 1
        summary['should_write'] += gold is not None
        summary['should_ask'] += case.action == 'ask'
        summary['correct_writes'] += selected is not None and selected == gold
        summary['wrong_writes'] += selected is not None and selected != gold
        summary['correct_asks'] += action == case.action == 'ask'
        summary['extra_asks'] += action == 'ask' and case.action != 'ask'
        summary['targets_available'] += gold is not None and gold in candidates
        outcome = None
        if selected is not None and store is not None:
            outcome = replay(store, tokenizer, selected)
            if outcome['changed']:
                summary['correct_commits' if selected == gold else 'wrong_commits'] += 1
            else:
                summary['no_change_or_rejected'] += 1
        rows.append(dict(pair=item.pair, expected=case.action, gold=gold, action=action, selected=selected,
                         candidates=candidates, probabilities=probabilities, transaction=outcome))
    summary['pairs'] = len(matches)
    summary['both_members_correct'] = sum(len(pair) == 2 and all(pair) for pair in matches.values())
    return dict(summary), rows


def make_journal(path, live, cases):
    parent = live.store
    store = JournalOpenVocabularyStore(path, parent.organism, parent.vocab, parent.sources, SEED).create(SLOTS)
    addresses = dict.fromkeys(address for case in cases for address in case.catalog)
    for i, (name, field) in enumerate(addresses):
        store.register(name, FIELD_NAMES[field])
        replay(store, live.dialogue.tokenizer, (name, field, f'初始资料{i + 1}'))
    return store


def verified_reopen(store):
    restored = JournalOpenVocabularyStore(store.path, store.organism, store.vocab, store.sources, SEED).reload()
    if (restored.revision != store.revision or restored.digests != store.digests
            or restored.version_events() != store.version_events()):
        raise ValueError('Reopening changed journal state')
    return dict(revision=restored.revision, events=len(restored.state.owners), sha256=sha(restored.path))


def oracle_replay(output, live, examples):
    cases = [item.case for item in examples]
    store = make_journal(output / 'manual.sqlite3', live, cases)
    options = candidate_sets(examples)
    rows = labels_for(examples)
    scores = F.one_hot(rows, 3).float().tolist()
    metrics, detail = estimate(examples, options, scores, .5, store=store, tokenizer=live.dialogue.tokenizer)
    return dict(metrics=metrics, rows=detail, journal=verified_reopen(store))


def read_negatives(review, labels):
    doc = json.loads(labels.read_text(encoding='utf8'))
    if doc['source_sha256'] != sha(review):
        raise ValueError('Reviewed negative provenance mismatch')
    cases, keys = natural_cases(review)
    select = {(row['dialogue'], row['turn'], row['field']) for row in doc['rows']
              if row['verdict'] == 'no_durable_update'}
    result = [case for case, key in zip(cases, keys, strict=True) if key in select]
    if len(result) != len(select):
        raise ValueError('Missing reviewed negative input')
    return result


def main(args):
    started = time.perf_counter()
    groups = {split: bound_cases(split) for split in FRAMES}
    cases = {split: [item.case for item in examples] for split, examples in groups.items()}
    names = [set(value) for value in NAMES.values()]
    words = [{value for field in mapping for value in field} for mapping in WORDS.values()]
    if any(sum(map(len, group)) != len(set.union(*group)) for group in (names, words)):
        raise ValueError('Train/development identity or value leakage')
    negatives = read_negatives(args.review, args.negatives)
    provenance = {str(p): sha(p) for p in (args.pointer, args.review, args.negatives)}
    args.output.mkdir(parents=True, exist_ok=False)
    live = open_live(args.output / 'empty.sqlite3', init=True, journal=True)
    model, tokenizer = live.dialogue.decoder.base, live.dialogue.tokenizer
    tokenizer.padding_side = 'right'
    pointer = torch.load(args.pointer, map_location='cpu', weights_only=True)
    if pointer['training_mode'] != 'mixed' or pointer['sources'] != live.store.sources:
        raise ValueError('Incorrect value-pointer checkpoint')
    reader = NaturalWriteHead(pointer['width']).to(model.device)
    reader.load_state_dict(pointer['state'], strict=True)
    reader.requires_grad_(False)
    held_pointer = score(reader.eval(), encode(model, tokenizer, cases['held'], 'mixed/held'))
    auto = [tuple((*row['address'], row['value']) for row in option if row['value']) for option in held_pointer]
    known = {split: candidate_sets(examples) for split, examples in groups.items()}
    truth = labels_for(groups['train'])
    torch.manual_seed(HEAD_SEED)
    initial = make_head(model.config.hidden_size).state_dict()
    reports = {}
    for label, full in (('latest', False), ('context', True)):
        data = {split: vectors(model, tokenizer, [case.turns for case in rows], known[split],
                               f'{label}/{split}', full=full) for split, rows in cases.items()}
        head = make_head(model.config.hidden_size).to(model.device)
        head.load_state_dict(initial, strict=True)
        losses = train_gate(head, data.pop('train')[0], truth)
        calibration = candidate_scores(head, data.pop('calibration'), cases['calibration'])
        cutoff = threshold(cases['calibration'], known['calibration'], calibration)
        held_scores = candidate_scores(head, data.pop('held'), cases['held'])
        fixed, _ = estimate(groups['held'], known['held'], held_scores, .5)
        report = dict(cutoff=cutoff, fixed=fixed, loss=losses)
        report['known'], report['known_rows'] = estimate(groups['held'], known['held'], held_scores, cutoff)
        if full:
            known_store = make_journal(args.output / 'known.sqlite3', live, cases['held'])
            report['known'], report['known_rows'] = estimate(groups['held'], known['held'], held_scores, cutoff,
                                                             store=known_store, tokenizer=tokenizer)
            auto_data = vectors(model, tokenizer, [case.turns for case in cases['held']], auto,
                                'context/mixed', full=True)
            auto_scores = candidate_scores(head, auto_data, cases['held'])
            auto_store = make_journal(args.output / 'automatic.sqlite3', live, cases['held'])
            report['automatic'], report['automatic_rows'] = estimate(groups['held'], auto, auto_scores, cutoff,
                                                                     store=auto_store, tokenizer=tokenizer)
            report['automatic_fixed'], _ = estimate(groups['held'], auto, auto_scores, .5)
            report['journals'] = dict(known=verified_reopen(known_store), automatic=verified_reopen(auto_store))
            negative_options = [((*case.target, case.value),) for case in negatives]
            negative_vectors = vectors(model, tokenizer, [case.turns for case in negatives], negative_options,
                                       'context/natural_negatives', full=True)
            raw_negatives = candidate_scores(head, negative_vectors, negatives)
            report['natural_negatives'] = dict(cases=len(negatives), fixed_accepts=sum(
                choose(options, scores, .5)[0] == 'write' for options, scores in zip(negative_options, raw_negatives)),
                calibrated_accepts=sum(choose(options, scores, cutoff)[0] == 'write'
                                       for options, scores in zip(negative_options, raw_negatives)))
        checkpoint = args.output / f'{label}.pt'
        atomic_save(dict(state={k: v.detach().cpu() for k, v in head.state_dict().items()}, width=model.config.hidden_size,
                         cutoff=cutoff, sources=live.store.sources, pointer_sha256=provenance[str(args.pointer)]), checkpoint)
        head.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['state'], strict=True)
        report['checkpoint_sha256'] = sha(checkpoint)
        reports[label] = report
        print(label, 'cutoff', cutoff, 'known', report['known'], 'automatic', report.get('automatic'), flush=True)
    if {str(p): sha(p) for p in (args.pointer, args.review, args.negatives)} != provenance:
        raise ValueError('A frozen experiment input changed')
    oracle = oracle_replay(args.output, live, groups['held'])
    write(args.output / 'result.json', dict(conditions=reports, oracle=oracle, sources=provenance,
                                            seconds=time.perf_counter() - started,
                                            splits={name: len(group) for name, group in groups.items()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pointer', 'review', 'negatives', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    main(parser.parse_args())
