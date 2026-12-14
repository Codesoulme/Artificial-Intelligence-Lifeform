"""Adapt only the value pointer to genuine task-slot spans, then measure transfer."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

from torch.nn import functional as F

from audit_spora_clause_write import grade_natural, natural_cases
from deepseek_output_aligned_memory import sha, torch, write
from spora.language_training import atomic_save
from spora_natural_write_pairs import contrast_cases
from spora_open_vocab_live import open_live
from train_spora_open_vocab_natural_write import (TRAIN_SEED, NaturalWriteHead, decide, encode, evaluate,
                                                 predictions, prior_cases, score)


MODES = {'synthetic': ('authored_training',), 'task_spans': ('task_training',),
         'mixed': ('authored_training', 'task_training')}
STEPS = 120


def value_examples(split):
    return [replace(case, catalog=(case.target,)) for case in contrast_cases(split) if case.action == 'write']


def adapt(head, corpora, schedule):
    head.requires_grad_(False)
    head.span_keys.requires_grad_(True)
    head.span_query.requires_grad_(True)
    params = [parameter for parameter in head.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=.001)
    sampler = torch.Generator().manual_seed(TRAIN_SEED)
    eligible = {name: corpus.spans.ge(0).nonzero().flatten() for name, corpus in corpora.items()}
    history = []
    for step in range(STEPS):
        name = schedule[step % len(schedule)]
        corpus = corpora[name]
        choices = eligible[name]
        indices = choices[torch.randint(len(choices), (16,), generator=sampler)]
        _, _, spans = predictions(head, corpus, indices)
        loss = F.cross_entropy(spans, corpus.spans[indices].to(spans.device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % 30 == 0:
            history.append(float(loss.detach()))
    return history


def action_scores(groups):
    return [[(row['address'], row['affinity'], row['intent']) for row in group] for group in groups]


def evaluate_pointer(head, corpora, keys, negatives, cutoff):
    groups = {key: score(head.eval(), corpora[key]) for key in ('natural_held', 'authored_held', 'prior')}
    natural, matches = grade_natural(corpora['natural_held'], groups['natural_held'], keys)
    natural['negative_cases'] = len(negatives)
    natural['negative_proposals_at_calibrated_cutoff'] = sum(
        decide(group, cutoff)[0] == 'write' for key, group in zip(keys, groups['natural_held'], strict=True)
        if key in negatives)
    natural['negative_proposals_at_fixed_cutoff'] = sum(
        decide(group, .5)[0] == 'write' for key, group in zip(keys, groups['natural_held'], strict=True)
        if key in negatives)
    authored, _ = evaluate(corpora['authored_held'].cases, groups['authored_held'], cutoff)
    prior, _ = evaluate(corpora['prior'].cases, groups['prior'], cutoff)
    summary = dict(natural=natural, authored=authored, prior=prior)
    return summary, matches, {key: action_scores(group) for key, group in groups.items()}


def main(args):
    started = time.perf_counter()
    training = args.training / 'spans.jsonl'
    manifest = json.loads((args.training / 'manifest.json').read_text(encoding='utf8'))
    if manifest['held_sha256'] != sha(args.held):
        raise ValueError('Training sample was prepared against a different development set')
    training_cases, train_keys = natural_cases(training)
    held_cases, held_keys = natural_cases(args.held)
    if {key[0] for key in train_keys} & {key[0] for key in held_keys}:
        raise ValueError('Dialogue overlap between natural training and development')
    negative_review = json.loads(args.negatives.read_text(encoding='utf8'))
    negatives = {(row['dialogue'], row['turn'], row['field']) for row in negative_review['rows']
                 if row['verdict'] == 'no_durable_update'}
    if negative_review['source_sha256'] != sha(args.held) or not negatives <= set(held_keys):
        raise ValueError('Negative review does not match the evaluation inputs')
    sources = {str(path): sha(path) for path in (training, args.held, args.negatives, args.parent)}
    args.output.mkdir(parents=True, exist_ok=False)
    live = open_live(args.output / 'empty.sqlite3', init=True, journal=True)
    model, tokenizer = live.dialogue.decoder.base, live.dialogue.tokenizer
    tokenizer.padding_side = 'right'
    parent = torch.load(args.parent, map_location='cpu', weights_only=True)
    if (parent['mode'] != 'whole_turn' or parent['sources'] != live.store.sources
            or parent['width'] != model.config.hidden_size):
        raise ValueError('Incompatible parent head')
    cases = dict(authored_training=value_examples('train'), task_training=training_cases,
                 natural_held=held_cases, authored_held=value_examples('held'), prior=prior_cases())
    corpora = {split: encode(model, tokenizer, rows, split, span_only=split in ('task_training', 'natural_held'))
               for split, rows in cases.items()}
    summary = {}
    head = NaturalWriteHead(parent['width']).to(model.device)
    head.load_state_dict(parent['state'], strict=True)
    baseline, baseline_matches, frozen_scores = evaluate_pointer(head, corpora, held_keys, negatives, parent['cutoff'])
    summary['parent'] = dict(metrics=baseline, rows=baseline_matches)
    print('parent', baseline, flush=True)
    for name, schedule in MODES.items():
        head.load_state_dict(parent['state'], strict=True)
        loss = adapt(head, corpora, schedule)
        metrics, matches, actions = evaluate_pointer(head, corpora, held_keys, negatives, parent['cutoff'])
        if frozen_scores != actions:
            raise ValueError('Pointer adaptation changed address or authority scores')
        path = args.output / f'{name}.pt'
        state = {key: value.detach().cpu() for key, value in head.state_dict().items()}
        atomic_save({**parent, 'state': state, 'training_mode': name, 'training_inputs': sources}, path)
        summary[name] = dict(metrics=metrics, rows=matches, loss=loss, sha256=sha(path))
        print(name, metrics, flush=True)
    if {str(path): sha(path) for path in (training, args.held, args.negatives, args.parent)} != sources:
        raise ValueError('Protected experiment inputs changed')
    write(args.output / 'result.json', dict(summary=summary, steps=STEPS, sources=sources,
                                            aligned={key: int(value.spans.ge(0).sum()) for key, value in corpora.items()},
                                            seconds=time.perf_counter() - started))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('training', 'held', 'negatives', 'parent', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    main(parser.parse_args())
