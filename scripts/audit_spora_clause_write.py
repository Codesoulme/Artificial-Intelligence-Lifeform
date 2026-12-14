"""Test clause-restricted and bidirectional span readouts on one frozen representation."""

import argparse
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
import re
import time

from torch import nn
from torch.nn import functional as F

from deepseek_output_aligned_memory import sha, torch, write
from spora.language_training import atomic_save
from spora_natural_write_pairs import SCENES, WriteCase, contrast_cases
from spora_open_vocab_live import open_live
from train_spora_open_vocab_natural_write import (
    TRAIN_SEED, NaturalWriteHead, cutoff_from_calibration, encode, evaluate, isolated_replay,
    mask_spans, predictions, prior_cases, score, train,
)


PUNCTUATION = re.compile(r'[，。；！？、]')


def clauses_for(corpus):
    masks = []
    for text, offsets, owners in zip(corpus.rendered, corpus.offsets, corpus.turns, strict=True):
        cuts = [match.end() for match in PUNCTUATION.finditer(text)]
        row = [(-1 if turn < 0 else turn * (len(cuts) + 1) + bisect_right(cuts, left))
               for (left, _), turn in zip(offsets.tolist(), owners.tolist(), strict=True)]
        masks.append(row)
    return torch.tensor(masks)


def aligned_in_clauses(corpus, clauses):
    count = 0
    width = clauses.shape[1]
    for index, span in enumerate(corpus.spans.tolist()):
        if span >= 0:
            start, end = divmod(span, width)
            count += bool(clauses[index, start] == clauses[index, end])
    return count


class ContextualSpanHead(NaturalWriteHead):
    """Summarize already observed tokens on both sides within each clause."""

    def __init__(self, width):
        super().__init__(width)
        self.local = nn.Linear(64, 64, bias=False)
        nn.init.zeros_(self.local.weight)

    def forward(self, hidden, end, clauses):
        context = self.states(hidden[torch.arange(len(end), device=end.device), end])
        keys = self.span_keys(F.normalize(hidden, dim=-1) * hidden.size(-1) ** .5)
        same = ((clauses[:, :, None] == clauses[:, None, :]) & (clauses[:, :, None] >= 0)).to(keys.dtype)
        neighborhood = (same @ keys) / same.sum(-1, keepdim=True).clamp_min(1)
        return self.readout(context, keys + self.local(neighborhood))


def clause_predictor(coverage, *, contextual):
    def predict(head, corpus, indices):
        device = next(head.parameters()).device
        clauses = coverage[id(corpus)][indices].to(device)
        hidden = corpus.hidden[indices].to(device=device, dtype=torch.float32)
        end = corpus.condition[indices].to(device)
        if contextual:
            bound, action, spans = head(hidden, end, clauses)
        else:
            bound, action, spans = head(hidden, end)
        return bound, action, mask_spans(spans, clauses)
    return predict


def natural_cases(source):
    roles = {'user': '用户', 'assistant': '助手'}
    cases, metadata = [], []
    seen = set()
    for line in source.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        key = row['dialogue'], row['turn'], row['field']
        if key in seen or row['visible'][-1]['role'] != 'user':
            raise ValueError('Duplicate candidate or invalid final speaker')
        seen.add(key)
        target = ('当前用户', row['field'])
        turns = tuple(f'{roles[turn["role"]]}：{turn["text"]}' for turn in row['visible'])
        start, end = row['value_span']
        text = row['visible'][-1]['text']
        if not 0 <= start < end <= len(text):
            raise ValueError('Span outside final user turn')
        cases.append(WriteCase(row['field'].split('-', 1)[0], turns, (target,), target, 'skip', text[start:end]))
        metadata.append(key)
    if not cases:
        raise ValueError('Expected natural evidence candidates')
    return cases, metadata


def grade_natural(corpus, groups, keys):
    domains = Counter()
    hits = Counter()
    rows = []
    for case, (prediction,), key in zip(corpus.cases, groups, keys, strict=True):
        correct = prediction['value'] == case.value
        hits[case.family] += correct
        domains[case.family] += 1
        exact_target = correct and prediction['source_turn'] == len(case.turns) - 1
        rows.append(dict(dialogue=key[0], turn=key[1], field=key[2], exact=correct, exact_target_turn=exact_target))
    return dict(total=len(rows), exact=sum(hits.values()),
                exact_target_turn=sum(row['exact_target_turn'] for row in rows),
                by_domain={domain: dict(exact=hits[domain], total=count) for domain, count in domains.items()}), rows


def item_metrics(cases, groups):
    pairs = {}
    by_family = {}
    for case, group in zip(cases, groups, strict=True):
        row = group[0]
        pairs.setdefault((case.family, case.catalog[0]), {})[case.action == 'write'] = row['intent'][2]
        if case.action == 'write':
            counts = by_family.setdefault(case.family, Counter())
            counts['total'] += 1
            selected = next(item for item in group if item['address'] == case.target)
            counts['value_exact'] += selected['value'] == case.value
    valid = [pair for pair in pairs.values() if len(pair) == 2]
    return dict(higher_write_score=sum(pair[True] > pair[False] for pair in valid), pairs=len(valid),
                value_by_family={key: dict(value) for key, value in by_family.items()})


def run_condition(mode, corpora, coverage, initial, live, output, natural_keys):
    directory = output / mode
    directory.mkdir()
    contextual = mode == 'clause_context'
    factory = ContextualSpanHead if contextual else NaturalWriteHead
    model = live.dialogue.decoder.base
    head = factory(model.config.hidden_size).to(model.device)
    loaded = head.load_state_dict(initial, strict=not contextual)
    if contextual and (set(loaded.missing_keys) != {'local.weight'} or loaded.unexpected_keys):
        raise ValueError('Clause head changed the common initialization')
    predict = predictions if mode == 'whole_turn' else clause_predictor(coverage, contextual=contextual)
    loss = train(head, corpora['train'], predict=predict)
    groups = {split: score(head.eval(), corpus, predict=predict) for split, corpus in corpora.items() if split != 'train'}
    cutoff = cutoff_from_calibration(corpora['calibration'].cases, groups['calibration'])
    fixed, calibrated, rows = {}, {}, {}
    for split in ('calibration', 'held', 'prior'):
        cases = corpora[split].cases
        fixed[split], _ = evaluate(cases, groups[split], .5)
        if split == 'calibration':
            calibrated[split], rows[split] = evaluate(cases, groups[split], cutoff)
        else:
            calibrated[split], rows[split] = isolated_replay(directory, split, live, cases, groups[split], cutoff)
    natural, rows['natural'] = grade_natural(corpora['natural'], groups['natural'], natural_keys)
    held_items = item_metrics(corpora['held'].cases, groups['held'])
    natural_corpus = corpora['natural']
    natural['aligned_slots'] = (int(natural_corpus.spans.ge(0).sum()) if mode == 'whole_turn'
                                else aligned_in_clauses(natural_corpus, coverage[id(natural_corpus)]))
    path = directory / 'head.pt'
    atomic_save(dict(mode=mode, width=model.config.hidden_size, cutoff=cutoff,
                     state={name: tensor.detach().cpu() for name, tensor in head.state_dict().items()},
                     sources=live.store.sources), path)
    stored = torch.load(path, map_location='cpu', weights_only=True)
    head.load_state_dict(stored['state'], strict=True)
    if score(head, corpora['held'], predict=predict) != groups['held']:
        raise ValueError('Reload changed held predictions')
    result = dict(cutoff=cutoff, loss=loss, fixed=fixed, calibrated=calibrated, natural=natural,
                  held_items=held_items, head_sha256=sha(path))
    write(directory / 'result.json', {**result, 'rows': rows})
    print(mode, 'held', fixed['held'], 'natural', natural, flush=True)
    return result


def main(output, review):
    started = time.perf_counter()
    cases = {split: contrast_cases(split) for split in SCENES}
    cases['prior'] = prior_cases()
    cases['natural'], natural_keys = natural_cases(review)
    review_sha = sha(review)
    output.mkdir(parents=True, exist_ok=False)
    live = open_live(output / 'empty.sqlite3', init=True, journal=True)
    model, tokenizer = live.dialogue.decoder.base, live.dialogue.tokenizer
    tokenizer.padding_side = 'right'
    corpora = {split: encode(model, tokenizer, group, split, span_only=split == 'natural')
               for split, group in cases.items()}
    coverage = {id(corpus): clauses_for(corpus) for corpus in corpora.values()}
    training = corpora['train']
    if aligned_in_clauses(training, coverage[id(training)]) != int(training.spans.ge(0).sum()):
        raise ValueError('Clause boundaries removed training labels')
    torch.manual_seed(TRAIN_SEED)
    initial = NaturalWriteHead(model.config.hidden_size).state_dict()
    modes = ('whole_turn', 'clause_mask', 'clause_context')
    results = {mode: run_condition(mode, corpora, coverage, initial, live, output, natural_keys) for mode in modes}
    if sha(review) != review_sha:
        raise ValueError('Natural evidence file changed during evaluation')
    write(output / 'result.json', dict(conditions=results, review_sha256=review_sha,
                                      sources=live.store.sources, seconds=time.perf_counter() - started))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    args = parser.parse_args()
    main(args.output, args.review)
