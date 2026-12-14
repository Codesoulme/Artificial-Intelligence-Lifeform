"""Train a clause evidence gate and test several verbatim values per address."""

import argparse
from collections import Counter
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re
import time

from torch import nn
from torch.nn import functional as F

from audit_spora_bound_write import (HEAD_SEED, candidate_sets, choose, estimate, make_head, make_journal,
                                    read_negatives, threshold, verified_reopen)
from deepseek_output_aligned_memory import sha, torch, write
from spora.language_training import atomic_save
from spora_bound_write_examples import FRAMES, bound_cases
from spora_open_vocab_live import open_live
from spora_ranked_write_candidates import coverage, rank_values, top_values
from train_spora_open_vocab_natural_write import NaturalWriteHead, encode, expected, score


CLAUSES = re.compile(r'[^，。！？；、]+')
ANCHOR = {
    'cancel': '替换过去的条目', 'quote': '请更新', 'field': '我确认', 'value': '按它更新档案',
    'ambiguity': '前面那条保存', 'hold': '已经决定', 'replace_context': '按刚才的提议保存',
    'defer': '批准这一条', 'different_person': '给', 'clarify_value': '最终录第一款',
    'change_mind': '换成', 'ordinal': '点头', 'last_open': '还没批', 'only_inquiry': '从今天起',
    'ambiguous_person': '只批准', 'offer_value': '我采',
    'real_positive_0': '确认留存', 'real_positive_1': '建一条长期记录',
    'real_positive_2': '录进长期记录', 'real_positive_3': '已经决定存下来',
    'real_control_0': '可以存档', 'real_control_1': '请收进留给下次查的资料',
}


def user_clauses(case):
    if not case.turns[-1].startswith('用户：'):
        raise ValueError('Expected the latest user turn')
    return list(CLAUSES.finditer(case.turns[-1][len('用户：'):]))


def explicit_continuations(cases, *, held):
    if held:
        statements = ('这一项可以存档，后面再问也按这一条查。', '说的这份已定，请收进留给下次查的资料。')
        family = 'real_control'
    else:
        statements = ('这项资料确认留存，之后我还要查。', '就照这份建一条长期记录。',
                      '请把这一项录进长期记录。', '这一项我已经决定存下来。')
        family = 'real_positive'
    results = []
    for i, case in enumerate(cases):
        index = i % len(statements)
        _, field = case.target
        offer = f'助手：需要把这次的{field}「{case.value}」留作以后能查的记录吗？'
        results.append(replace(case, family=f'{family}_{index}', turns=(*case.turns, offer, '用户：' + statements[index]),
                               action='write'))
    return results


def evidence_label(case, candidate, parts):
    if expected(case) != candidate:
        return 0
    indices = [i + 1 for i, part in enumerate(parts) if ANCHOR[case.family] in part.group()]
    if len(indices) != 1:
        raise ValueError(f'Cannot identify the evidence clause in {case.family}')
    return indices[0]


@dataclass
class EvidenceData:
    global_hidden: torch.Tensor
    user_hidden: torch.Tensor
    valid: torch.Tensor
    owners: torch.Tensor
    actions: torch.Tensor
    anchors: torch.Tensor
    passages: list
    cases: int


@torch.no_grad()
def encode_evidence(model, tokenizer, cases, options, label):
    texts, segments, owners, actions, anchors, phrases = [], [], [], [], [], []
    for i, (case, candidates) in enumerate(zip(cases, options, strict=True)):
        parts = user_clauses(case)
        visible = '\n'.join(case.turns)
        for candidate in candidates:
            name, field, value = candidate
            question = f'拟写入的事项：{name}的{field}为「{value}」。\n当前对话：\n{visible}\n授权判断：'
            text = tokenizer.apply_chat_template([dict(role='user', content=question)], tokenize=False)
            start = text.index(question) + len(question) - len('\n授权判断：') - len(case.turns[-1]) + len('用户：')
            texts.append(text)
            segments.append([(start + part.start(), start + part.end()) for part in parts])
            phrases.append([part.group() for part in parts])
            owners.append(i)
            anchor = evidence_label(case, candidate, parts)
            anchors.append(anchor)
            actions.append(2 if anchor else int(case.action == 'ask' and value in visible))
    if not texts:
        raise ValueError(f'No candidates in {label}')
    inputs = tokenizer(texts, return_tensors='pt', padding=True, return_offsets_mapping=True, add_special_tokens=False)
    offsets = inputs.pop('offset_mapping')
    ends = inputs['attention_mask'].sum(1) - 1
    clauses = max(map(len, segments))
    masks = torch.zeros((len(texts), clauses, offsets.shape[1]), dtype=torch.bool)
    for i, entries in enumerate(segments):
        left, right = offsets[i].unbind(1)
        for j, (begin, end) in enumerate(entries):
            masks[i, j] = (left >= begin) & (right <= end) & (left < right)
        if anchors[i] and not masks[i, anchors[i] - 1].any():
            raise ValueError('An annotated phrase was lost in tokenization')
    global_hidden = torch.empty((len(texts), model.config.hidden_size), dtype=torch.float16)
    user_hidden = torch.empty((len(texts), clauses, model.config.hidden_size), dtype=torch.float16)
    order = ends.argsort(stable=True)
    for start in range(0, len(texts), 8):
        rows = order[start:start + 8]
        end = int(ends[rows].max()) + 1
        batch = {key: value[rows, :end].to(model.device) for key, value in inputs.items()}
        output = model.model(**batch, use_cache=False).last_hidden_state
        global_hidden[rows] = output[torch.arange(len(rows), device=model.device), ends[rows].to(model.device)].cpu()
        weights = masks[rows, :, :end].to(device=model.device, dtype=output.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1)
        user_hidden[rows] = (weights @ output).cpu()
        if (start // 8 + 1) % 16 == 0 or start + 8 >= len(texts):
            print(f'Encoded {label} {min(start + 8, len(texts))}/{len(texts)}', flush=True)
    return EvidenceData(global_hidden, user_hidden, masks.any(-1), torch.tensor(owners), torch.tensor(actions),
                        torch.tensor(anchors), phrases, len(cases))


class EvidenceGate(nn.Module):
    def __init__(self, width, *, grounded):
        super().__init__()
        self.action = make_head(width)
        self.grounded = grounded
        if grounded:
            self.query = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48))
            self.keys = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48))
            self.no_evidence = nn.Linear(48, 1)

    def forward(self, context, user, valid):
        action = self.action(context)
        if not self.grounded:
            return action, None
        query = self.query(context)
        logits = (self.keys(user) * query[:, None]).sum(-1) / 48 ** .5
        evidence = torch.cat((self.no_evidence(query), logits.masked_fill(~valid, float('-inf'))), dim=1)
        return action, evidence


def forward(model, corpus, rows):
    device = next(model.parameters()).device
    return model(corpus.global_hidden[rows].to(device=device, dtype=torch.float32),
                 corpus.user_hidden[rows].to(device=device, dtype=torch.float32), corpus.valid[rows].to(device))


def train(model, corpus):
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    order = torch.Generator().manual_seed(HEAD_SEED)
    weights = corpus.actions.bincount(minlength=3).float().clamp_min(1).rsqrt().to(device)
    history = []
    for _ in range(14):
        losses = []
        for group in torch.randperm(corpus.cases, generator=order).split(12):
            rows = torch.isin(corpus.owners, group).nonzero().flatten()
            target = corpus.actions[rows].to(device)
            owner = corpus.owners[rows].to(device)
            action, evidence = forward(model, corpus, rows)
            loss = F.cross_entropy(action, target, weight=weights)
            margins = action[:, 2] - action[:, :2].logsumexp(-1)
            contrasts = (owner[:, None] == owner[None]) & (target[:, None] == 2) & (target[None] != 2)
            if contrasts.any():
                differences = margins[:, None] - margins[None]
                loss = loss + .4 * F.softplus(.8 - differences[contrasts]).mean()
            if evidence is not None:
                loss = loss + .7 * F.cross_entropy(evidence, corpus.anchors[rows].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(sum(losses) / len(losses))
    return history


@torch.no_grad()
def score_evidence(model, corpus):
    scores, explanations = ([[] for _ in range(corpus.cases)] for _ in range(2))
    probe = Counter()
    for rows in torch.arange(len(corpus.owners)).split(64):
        action, evidence = forward(model.eval(), corpus, rows)
        actions = action.softmax(-1)
        selected = [0] * len(rows)
        if evidence is not None:
            probabilities = evidence.softmax(-1)
            confidence, indices = probabilities.max(-1)
            selected = indices.tolist()
            approved = actions[:, 2] * confidence * indices.ne(0)
            actions[:, 0] += actions[:, 2] - approved
            actions[:, 2] = approved
        for row, probability, anchor in zip(rows.tolist(), actions.tolist(), selected, strict=True):
            owner = int(corpus.owners[row])
            scores[owner].append(probability)
            explanations[owner].append(corpus.passages[row][anchor - 1] if anchor else None)
            expected_anchor = int(corpus.anchors[row])
            if evidence is not None:
                probe['positive_evidence_total' if expected_anchor else 'null_evidence_total'] += 1
                probe['positive_evidence_correct' if expected_anchor else 'null_evidence_correct'] += anchor == expected_anchor
    return scores, explanations, dict(probe)


def measure(model, data, cases, groups, known, auto, negatives, controls, live, directory, *, grounded):
    scored = {split: score_evidence(model, value) for split, value in data.items() if split != 'train'}
    cuts = {kind: threshold(cases['calibration'], opts['calibration'], scored[f'{kind}/calibration'][0])
            for kind, opts in (('known', known), ('auto', auto))}
    report = {'thresholds': cuts}
    for kind, opts in (('known', known), ('auto', auto)):
        probabilities, phrases, probe = scored[f'{kind}/held']
        metrics, rows = estimate(groups['held'], opts['held'], probabilities, cuts[kind])
        fixed, _ = estimate(groups['held'], opts['held'], probabilities, .5)
        if grounded and kind == 'auto':
            store = make_journal(directory / 'automatic.sqlite3', live, cases['held'])
            metrics, rows = estimate(groups['held'], opts['held'], probabilities, cuts[kind],
                                      store=store, tokenizer=live.dialogue.tokenizer)
            report['journal'] = verified_reopen(store)
        for row, phrases_by_candidate in zip(rows, phrases, strict=True):
            row['evidence_clauses'] = phrases_by_candidate
        report[kind] = dict(calibrated=metrics, fixed=fixed, evidence=probe, rows=rows)
    negative_probabilities, _, probe = scored['negatives']
    report['negatives'] = dict(cases=len(negatives), evidence=probe, **{
        f'accepted_{label}': sum(choose(((*case.target, case.value),), p, cutoff)[0] == 'write'
                                 for case, p in zip(negatives, negative_probabilities, strict=True))
        for label, cutoff in (('fixed', .5), ('known', cuts['known']), ('auto', cuts['auto']))})
    control_probabilities, _, control_probe = scored['explicit_controls']
    report['explicit_controls'] = dict(cases=len(controls), evidence=control_probe, **{
        f'accepted_{label}': sum(choose((expected(case),), p, cutoff)[0] == 'write'
                                for case, p in zip(controls, control_probabilities, strict=True))
        for label, cutoff in (('fixed', .5), ('known', cuts['known']), ('auto', cuts['auto']))})
    return report


def main(args):
    started = time.perf_counter()
    groups = {split: bound_cases(split) for split in FRAMES}
    cases = {split: [item.case for item in examples] for split, examples in groups.items()}
    known = {split: candidate_sets(examples) for split, examples in groups.items()}
    for split, group in cases.items():
        for case, choices in zip(group, known[split], strict=True):
            parts = user_clauses(case)
            for candidate in choices:
                evidence_label(case, candidate, parts)
    more_negatives = read_negatives(args.training_review, args.training_negative_labels)
    negatives = read_negatives(args.held_review, args.held_negative_labels)
    training_ids = {row['dialogue'] for row in json.loads(args.training_negative_labels.read_text(encoding='utf8'))['rows']}
    held_ids = {row['dialogue'] for row in json.loads(args.held_negative_labels.read_text(encoding='utf8'))['rows']}
    if training_ids & held_ids:
        raise ValueError('Reviewed training and held dialogues overlap')
    controls = explicit_continuations(negatives, held=True)
    for case in (*more_negatives, *explicit_continuations(more_negatives, held=False)):
        cases['train'].append(case)
        known['train'].append(((*case.target, case.value),))
    inputs = (args.pointer, args.training_review, args.training_negative_labels, args.held_review, args.held_negative_labels)
    fingerprints = {str(path): sha(path) for path in inputs}
    args.output.mkdir(parents=True, exist_ok=False)
    live = open_live(args.output / 'empty.sqlite3', init=True, journal=True)
    model, tokenizer = live.dialogue.decoder.base, live.dialogue.tokenizer
    tokenizer.padding_side = 'right'
    pointer = torch.load(args.pointer, map_location='cpu', weights_only=True)
    if pointer['training_mode'] != 'mixed' or pointer['sources'] != live.store.sources:
        raise ValueError('Incorrect value-pointer checkpoint')
    reader = NaturalWriteHead(pointer['width']).to(model.device)
    reader.load_state_dict(pointer['state'], strict=True)
    ranked, auto, recall = {}, {}, {}
    for split in ('calibration', 'held'):
        corpus = encode(model, tokenizer, cases[split], f'rank/{split}')
        ranked[split] = rank_values(reader.eval(), corpus, 5)
        baseline = [tuple((*row['address'], row['value']) for row in option if row['value'])
                    for option in score(reader, corpus)]
        if baseline != top_values(ranked[split], 1):
            raise ValueError('Top-one candidates changed relative to the existing pointer')
        auto[split] = top_values(ranked[split], 3)
        recall[split] = coverage(cases[split], ranked[split])
        print(split, 'candidate coverage', recall[split], flush=True)
    write(args.output / 'ranked.json', dict(coverage=recall, candidates=ranked, pointer_sha256=sha(args.pointer)))
    data = {'train': encode_evidence(model, tokenizer, cases['train'], known['train'], 'train')}
    for kind, choices in (('known', known), ('auto', auto)):
        for split in ('calibration', 'held'):
            label = f'{kind}/{split}'
            data[label] = encode_evidence(model, tokenizer, cases[split], choices[split], label)
    negative_options = [((*case.target, case.value),) for case in negatives]
    data['negatives'] = encode_evidence(model, tokenizer, negatives, negative_options, 'negatives')
    data['explicit_controls'] = encode_evidence(model, tokenizer, controls,
                                                [(expected(case),) for case in controls], 'explicit_controls')
    torch.manual_seed(HEAD_SEED)
    initial = make_head(model.config.hidden_size).state_dict()
    reports = {}
    for label, grounded in (('classification', False), ('evidence', True)):
        head = EvidenceGate(model.config.hidden_size, grounded=grounded).to(model.device)
        head.action.load_state_dict(initial, strict=True)
        loss = train(head, data['train'])
        report = measure(head, data, cases, groups, known, auto, negatives, controls, live, args.output,
                         grounded=grounded)
        checkpoint = args.output / f'{label}.pt'
        atomic_save(dict(state={k: v.detach().cpu() for k, v in head.state_dict().items()}, grounded=grounded,
                         width=model.config.hidden_size, sources=live.store.sources, inputs=fingerprints,
                         thresholds=report['thresholds']), checkpoint)
        head.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu')['state'], strict=True)
        reports[label] = {**report, 'checkpoint_sha256': sha(checkpoint), 'loss': loss}
        print(label, 'known', report['known']['calibrated'], 'automatic', report['auto']['calibrated'],
              'negatives', report['negatives'], flush=True)
    if {str(path): sha(path) for path in inputs} != fingerprints:
        raise ValueError('A frozen study input changed')
    write(args.output / 'result.json', dict(coverage=recall, conditions=reports, sources=fingerprints,
                                            seconds=time.perf_counter() - started))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pointer', 'training-review', 'training-negative-labels', 'held-review', 'held-negative-labels', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    main(parser.parse_args())
