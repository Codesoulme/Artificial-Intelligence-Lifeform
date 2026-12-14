"""Train cross-turn evidence links and replay authorized updates in private journals."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import time

from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from audit_spora_bound_write import HEAD_SEED, candidate_sets, choose, estimate, make_journal, read_negatives, threshold, verified_reopen
from audit_spora_write_evidence import CLAUSES, evidence_label, explicit_continuations, user_clauses
from deepseek_output_aligned_memory import sha, torch, write
from spora.language_training import atomic_save
from spora.research_event_link import EventLinkHead
from spora_bound_write_examples import FRAMES, NAMES, WORDS, bound_cases
from spora_link_fresh_examples import NAMES as FRESH_NAMES, VALUES as FRESH_VALUES, cases as fresh_cases
from spora_open_vocab_live import open_live
from spora_ranked_write_candidates import coverage, rank_values, top_values
from train_spora_open_vocab_natural_write import NaturalWriteHead, encode, expected


@dataclass(frozen=True)
class Target:
    source: tuple | None = None
    cue: tuple | None = None


def literal_positions(text, value):
    start = text.find(value)
    while start >= 0:
        yield start, start + len(value)
        start = text.find(value, start + len(value))


def load_targets(path, groups):
    manifest = json.loads(path.with_name('manifest.json').read_text(encoding='utf-8'))
    if sha(path) != manifest['sha256']:
        raise ValueError('Cross-turn annotations changed')
    rows = {split: [] for split in FRAMES}
    for entry in map(json.loads, path.read_text(encoding='utf-8').splitlines()):
        rows[entry['split']].append(entry)
    targets = {}
    for split, group in groups.items():
        targets[split] = []
        for member, entry in zip(group, rows[split], strict=True):
            case = member.case
            gold = expected(case)
            if (entry['episode'] != member.pair or tuple(entry['turns']) != case.turns
                    or (tuple(entry['selected']) if entry['selected'] else None) != gold):
                raise ValueError('Annotation does not match the evaluation episode')
            if gold is None:
                targets[split].append(Target())
                continue
            source, = entry['value_provenance']
            cue = entry['user_evidence']
            targets[split].append(Target((source['turn'], *source['characters']), (cue['turn'], *cue['characters'])))
    return targets


def fresh_target(case, phrase):
    if case.action != 'write':
        return Target()
    where, = [(turn, left, right) for turn, text in enumerate(case.turns)
              for left, right in literal_positions(text.partition('：')[2], case.value)]
    clause, = [part for part in user_clauses(case) if phrase in part.group()]
    return Target(where, (len(case.turns) - 1, *clause.span()))


def confirmation_target(case):
    parts = user_clauses(case)
    cue = parts[evidence_label(case, expected(case), parts) - 1]
    offer = len(case.turns) - 2
    source, = list(literal_positions(case.turns[offer].partition('：')[2], case.value))
    return Target((offer, *source), (len(case.turns) - 1, *cue.span()))


@dataclass
class Shared:
    hidden: torch.Tensor
    context: torch.Tensor
    offsets: torch.Tensor
    begins: list

    def span(self, row, turn, left, right):
        origin = self.begins[row][turn]
        lefts, rights = self.offsets[row].unbind(1)
        mask = (rights > origin + left) & (lefts < origin + right) & (lefts < rights)
        if not mask.any():
            raise ValueError('No token overlaps a visible span')
        return self.hidden[row, mask].float().mean(0).half()


@torch.no_grad()
def encode_shared(model, tokenizer, cases, label):
    texts, begins = [], []
    for case in cases:
        question = '可见对话：\n' + '\n'.join(case.turns) + '\n下一步的决定：'
        rendered = tokenizer.apply_chat_template([dict(role='user', content=question)], tokenize=False)
        index = rendered.index(question) + len('可见对话：\n')
        offsets = []
        for turn in case.turns:
            role, separator, _ = turn.partition('：')
            if role not in ('用户', '助手') or not separator:
                raise ValueError('Missing supported dialogue role')
            offsets.append(index + len(role) + len(separator))
            index += len(turn) + 1
        texts.append(rendered)
        begins.append(offsets)
    encoded = tokenizer(texts, return_tensors='pt', padding=True, return_offsets_mapping=True, add_special_tokens=False)
    offsets = encoded.pop('offset_mapping')
    ends = encoded['attention_mask'].sum(1) - 1
    hidden = torch.zeros((len(texts), offsets.shape[1], model.config.hidden_size), dtype=torch.float16)
    context = torch.empty((len(texts), model.config.hidden_size), dtype=torch.float16)
    order = ends.argsort(stable=True)
    for start in range(0, len(texts), 8):
        rows = order[start:start + 8]
        length = int(ends[rows].max()) + 1
        batch = {key: value[rows, :length].to(model.device) for key, value in encoded.items()}
        state = model.model(**batch, use_cache=False).last_hidden_state.cpu()
        hidden[rows, :length] = state
        context[rows] = state[torch.arange(len(rows)), ends[rows]]
    print(f'Encoded {label}: {len(texts)} dialogues', flush=True)
    return Shared(hidden, context, offsets, begins)


@torch.no_grad()
def embed_labels(model, tokenizer, labels):
    tokens = tokenizer(labels, padding=True, return_tensors='pt', add_special_tokens=False).to(model.device)
    vectors = model.get_input_embeddings()(tokens['input_ids'])
    valid = tokens['attention_mask'].unsqueeze(-1).to(vectors.dtype)
    return ((vectors * valid).sum(1) / valid.sum(1).clamp_min(1)).cpu()


@dataclass
class LinkData:
    inputs: tuple
    owners: torch.Tensor
    labels: torch.Tensor
    source_targets: torch.Tensor
    cue_targets: torch.Tensor
    source_locations: list
    cue_locations: list
    episodes: int


def candidate_states(model, tokenizer, shared, cases, options, targets):
    contexts, addresses, surface, sources, position, available, cues, user_masks = ([] for _ in range(8))
    owners, labels, source_targets, cue_targets, source_locations, cue_locations = ([] for _ in range(6))
    width = model.config.hidden_size
    for row, (case, candidates, target) in enumerate(zip(cases, options, targets, strict=True)):
        latest = len(case.turns) - 1
        clauses = [list(CLAUSES.finditer(turn.partition('：')[2])) for turn in case.turns]
        cue_spans = [(latest, *part.span()) for part in clauses[-1]]
        user_state = torch.stack([shared.span(row, *span) for span in cue_spans])
        for candidate in candidates:
            name, field, value = candidate
            where, proposal, metadata = [], [], []
            for turn, text in enumerate(case.turns):
                role, _, body = text.partition('：')
                for left, right in literal_positions(body, value):
                    span = turn, left, right
                    part = next((p for p in clauses[turn] if p.start() <= left < p.end()), None)
                    context_span = (part.start(), max(part.end(), right)) if part else (left, right)
                    local = shared.span(row, turn, *context_span)
                    proposal.append(torch.cat((shared.span(row, *span), local)))
                    metadata.append((float(role == '助手'), turn / max(1, latest), float(turn == latest),
                                     float(name in body), float(field in body), left / len(body), right / len(body)))
                    where.append(span)
            positive = candidate == expected(case)
            source_targets.append(where.index(target.source) + 1 if positive else 0)
            cue_targets.append(cue_spans.index(target.cue) + 1 if positive else 0)
            contexts.append(shared.context[row])
            addresses.append(f'{name}的{field}')
            surface.append(value)
            sources.append(torch.stack(proposal) if proposal else torch.zeros((1, 2 * width), dtype=torch.float16))
            position.append(torch.tensor(metadata if metadata else [(0.,) * 7]))
            available.append(torch.full((max(1, len(where)),), bool(where)))
            cues.append(user_state)
            user_masks.append(torch.ones(len(user_state), dtype=torch.bool))
            owners.append(row)
            labels.append(2 if positive else int(case.action == 'ask' and bool(where)))
            source_locations.append(where)
            cue_locations.append(cue_spans)
    inputs = (torch.stack(contexts), embed_labels(model, tokenizer, addresses), embed_labels(model, tokenizer, surface),
              *(pad_sequence(group, batch_first=True) for group in (sources, position, available, cues, user_masks)))
    return LinkData(inputs, torch.tensor(owners), torch.tensor(labels), torch.tensor(source_targets),
                    torch.tensor(cue_targets), source_locations, cue_locations, len(cases))


def forward(head, data, rows):
    device = next(head.parameters()).device
    inputs = [column[rows].to(device=device, dtype=torch.bool if column.dtype == torch.bool else torch.float32)
              for column in data.inputs]
    return head(*inputs)


def train(head, data):
    opt = torch.optim.AdamW(head.parameters(), lr=.001)
    device = next(head.parameters()).device
    generator = torch.Generator().manual_seed(HEAD_SEED)
    weights = data.labels.bincount(minlength=3).clamp_min(1).float().rsqrt().to(device)
    history = []
    for _ in range(16):
        losses = []
        for group in torch.randperm(data.episodes, generator=generator).split(12):
            rows = torch.isin(data.owners, group).nonzero().flatten()
            labels = data.labels[rows].to(device)
            owners = data.owners[rows].to(device)
            logits, source, cue = forward(head, data, rows)
            loss = F.cross_entropy(logits, labels, weight=weights)
            signed = logits[:, 2] - logits[:, :2].logsumexp(-1)
            contrast = ((owners[:, None] == owners[None]) & (labels[:, None] == 2) & (labels[None] != 2))
            if contrast.any():
                loss = loss + .4 * F.softplus(.8 - (signed[:, None] - signed[None])[contrast]).mean()
            if source is not None:
                loss = loss + .6 * F.cross_entropy(source, data.source_targets[rows].to(device))
                loss = loss + .6 * F.cross_entropy(cue, data.cue_targets[rows].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
        history.append(sum(losses) / len(losses))
    return history


@torch.no_grad()
def score(head, data):
    predictions, spans = ([[] for _ in range(data.episodes)] for _ in range(2))
    audit = Counter()
    for rows in torch.arange(len(data.owners)).split(64):
        logits, source, cue = forward(head.eval(), data, rows)
        action = logits.softmax(-1)
        if source is None:
            selected_source = selected_cue = [0] * len(rows)
        else:
            source_conf, source_ids = source.softmax(-1).max(-1)
            cue_conf, cue_ids = cue.softmax(-1).max(-1)
            selected_source, selected_cue = source_ids.tolist(), cue_ids.tolist()
            approved = action[:, 2] * torch.minimum(source_conf, cue_conf) * source_ids.ne(0) * cue_ids.ne(0)
            action[:, 0] += action[:, 2] - approved
            action[:, 2] = approved
        for row, probability, origin, support in zip(rows.tolist(), action.tolist(), selected_source, selected_cue, strict=True):
            i = int(data.owners[row])
            predictions[i].append(probability)
            spans[i].append(dict(source=data.source_locations[row][origin - 1] if origin else None,
                                 cue=data.cue_locations[row][support - 1] if support else None))
            if source is not None:
                true_source, true_cue = int(data.source_targets[row]), int(data.cue_targets[row])
                group = 'positive' if true_source else 'null'
                audit[f'{group}_total'] += 1
                audit[f'{group}_source'] += origin == true_source
                audit[f'{group}_cue'] += support == true_cue
                audit[f'{group}_joint'] += origin == true_source and support == true_cue
                if true_source and data.source_locations[row][true_source - 1][0] != data.cue_locations[row][true_cue - 1][0]:
                    audit['cross_turn_total'] += 1
                    audit['cross_turn_joint'] += origin == true_source and support == true_cue
    return predictions, spans, dict(audit)


def evaluate_model(head, data, episodes, cases, options, negatives, controls, live, output):
    scores = {split: score(head, rows) for split, rows in data.items() if split != 'train'}
    cutoffs = {kind: threshold(cases['calibration'], options[kind]['calibration'], scores[f'{kind}/calibration'][0])
               for kind in ('known', 'automatic')}
    results = {'thresholds': cutoffs}
    for kind, cutoff in cutoffs.items():
        for split in ('held', 'fresh'):
            label = f'{kind}/{split}'
            probabilities, locations, evidence = scores[label]
            group = episodes[split]
            candidates = options[kind][split]
            fixed, _ = estimate(group, candidates, probabilities, .5)
            store = None
            if head.linked and kind == 'automatic':
                store = make_journal(output / f'{split}-automatic.sqlite3', live, cases[split])
            calibrated, rows = estimate(group, candidates, probabilities, cutoff, store=store,
                                        tokenizer=live.dialogue.tokenizer)
            for row, links in zip(rows, locations, strict=True):
                row['locations'] = links
            result = dict(calibrated=calibrated, fixed=fixed, evidence=evidence, rows=rows)
            if store is not None:
                result['journal'] = verified_reopen(store)
            results[label] = result
            print('linked' if head.linked else 'pooled', label, calibrated, evidence, flush=True)
    for label, group in (('negative', negatives), ('explicit', controls)):
        probabilities, _, evidence = scores[label]
        results[label] = dict(cases=len(group), evidence=evidence, **{
            f'accepted_{kind}': sum(choose(((*case.target, case.value),), probability, cutoff)[0] == 'write'
                                    for case, probability in zip(group, probabilities, strict=True))
            for kind, cutoff in (('fixed', .5), *cutoffs.items())})
    return results


def main(args):
    started = time.perf_counter()
    episodes = {split: bound_cases(split) for split in FRAMES}
    targets = load_targets(args.links, episodes)
    old_names = {name for names in NAMES.values() for name in names}
    old_values = {value for fields in WORDS.values() for values in fields for value in values}
    if old_names & set(FRESH_NAMES) or old_values & {value for values in FRESH_VALUES for value in values}:
        raise ValueError('Fresh evaluation reuses a training name or value')
    extra = fresh_cases()
    episodes['fresh'] = [member for member, _ in extra]
    targets['fresh'] = [fresh_target(member.case, phrase) for member, phrase in extra]
    cases = {split: [member.case for member in rows] for split, rows in episodes.items()}
    known = {split: candidate_sets(rows) for split, rows in episodes.items()}
    stored_ranks = json.loads(args.ranked.read_text(encoding='utf-8'))
    if stored_ranks['pointer_sha256'] != sha(args.pointer):
        raise ValueError('Ranked input and frozen pointer differ')
    automatic = {split: [tuple(tuple(candidate) for candidate in group)
                         for group in top_values(stored_ranks['candidates'][split], 3)]
                 for split in ('calibration', 'held')}
    for split, options in automatic.items():
        for case, candidates in zip(cases[split], options, strict=True):
            if any(tuple(candidate[:2]) not in case.catalog or not any(candidate[2] in t for t in case.turns)
                   for candidate in candidates):
                raise ValueError('Stored candidate does not belong to the matching visible dialogue')
    more_negatives = read_negatives(args.training_review, args.training_negative_labels)
    negatives = read_negatives(args.held_review, args.held_negative_labels)
    training_ids = {row['dialogue'] for row in json.loads(args.training_negative_labels.read_text(encoding='utf-8'))['rows']}
    held_ids = {row['dialogue'] for row in json.loads(args.held_negative_labels.read_text(encoding='utf-8'))['rows']}
    if training_ids & held_ids:
        raise ValueError('Training and held natural dialogues overlap')
    controls = explicit_continuations(negatives, held=True)
    for case in (*more_negatives, *explicit_continuations(more_negatives, held=False)):
        cases['train'].append(case)
        known['train'].append(((*case.target, case.value),))
        targets['train'].append(confirmation_target(case) if case.action == 'write' else Target())
    inputs = (args.pointer, args.ranked, args.links, args.training_review, args.training_negative_labels,
              args.held_review, args.held_negative_labels)
    provenance = {str(path): sha(path) for path in inputs}
    args.output.mkdir(parents=True, exist_ok=False)
    live = open_live(args.output / 'empty.sqlite3', init=True, journal=True)
    model, tokenizer = live.dialogue.decoder.base, live.dialogue.tokenizer
    tokenizer.padding_side = 'right'
    pointer = torch.load(args.pointer, weights_only=True, map_location='cpu')
    if pointer['sources'] != live.store.sources or pointer['training_mode'] != 'mixed':
        raise ValueError('Incorrect frozen value model')
    reader = NaturalWriteHead(pointer['width']).to(model.device)
    reader.load_state_dict(pointer['state'], strict=True)
    ranked = rank_values(reader.eval(), encode(model, tokenizer, cases['fresh'], 'rank/fresh'), 5)
    automatic['fresh'] = top_values(ranked, 3)
    fresh_coverage = coverage(cases['fresh'], ranked)
    print('Fresh candidate coverage', fresh_coverage, flush=True)
    data = {}
    for split, group in cases.items():
        shared = encode_shared(model, tokenizer, group, split)
        if split == 'train':
            data['train'] = candidate_states(model, tokenizer, shared, group, known[split], targets[split])
        else:
            for kind, candidates in (('known', known[split]), ('automatic', automatic[split])):
                data[f'{kind}/{split}'] = candidate_states(model, tokenizer, shared, group, candidates, targets[split])
    for label, group, evidence in (('negative', negatives, [Target() for _ in negatives]),
                                   ('explicit', controls, [confirmation_target(case) for case in controls])):
        shared = encode_shared(model, tokenizer, group, label)
        options = [((*case.target, case.value),) for case in group]
        data[label] = candidate_states(model, tokenizer, shared, group, options, evidence)
    torch.manual_seed(HEAD_SEED)
    initial = EventLinkHead(model.config.hidden_size, linked=False).state_dict()
    results = {}
    for label, linked in (('pooled', False), ('linked', True)):
        head = EventLinkHead(model.config.hidden_size, linked=linked).to(model.device)
        loaded = head.load_state_dict(initial, strict=not linked)
        if linked and (loaded.unexpected_keys or any(key.split('.')[0] not in {
                'proposal_query', 'cue_query', 'no_proposal', 'no_cue'} for key in loaded.missing_keys)):
            raise ValueError('Common model parameters did not share the initialization')
        losses = train(head, data['train'])
        options = {'known': known, 'automatic': automatic}
        result = evaluate_model(head, data, episodes, cases, options, negatives, controls, live, args.output)
        checkpoint = args.output / f'{label}.pt'
        atomic_save(dict(state={k: v.detach().cpu() for k, v in head.state_dict().items()},
                         width=model.config.hidden_size, linked=linked, sources=live.store.sources,
                         inputs=provenance, thresholds=result['thresholds']), checkpoint)
        expected_scores = score(head, data['automatic/fresh'])[0]
        head.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['state'], strict=True)
        if score(head, data['automatic/fresh'])[0] != expected_scores:
            raise ValueError('Reload changed fresh automatic scores')
        results[label] = {**result, 'head_sha256': sha(checkpoint), 'loss': losses}
    if {str(path): sha(path) for path in inputs} != provenance:
        raise ValueError('Frozen experiment inputs changed')
    write(args.output / 'result.json', dict(conditions=results, sources=provenance, fresh_coverage=fresh_coverage,
                                            cases={name: len(group) for name, group in cases.items()},
                                            seconds=time.perf_counter() - started))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('links', 'ranked', 'pointer', 'training-review', 'training-negative-labels', 'held-review',
                 'held-negative-labels', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    main(parser.parse_args())
