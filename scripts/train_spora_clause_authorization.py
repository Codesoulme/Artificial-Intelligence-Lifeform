"""Compare standalone clause evidence with full-turn subject authorization."""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
import re
from time import perf_counter

from scripts.audit_spora_relation_updates import (
    FILES, MODEL, SEED, FrozenTurnFeatures, RelationBinding, RelationTurnGate, atomic_save, atoms,
    digest, frozen_digest, replay, span, store_json, torch, using,
)
from scripts.audit_spora_revision_span_evidence import fit, verified_weights
from scripts.audit_spora_scoped_revision import bank_records, load_frozen_study, summarize
from scripts.audit_spora_stateful_revision import RevisionMode
from scripts.train_spora_paired_authorization import (
    measure_calibration, paired_scores, predict_mask, selected_routes, study_groups,
)
from scripts.train_spora_subject_authorization import (
    KEEP, REGISTER, SubjectAuthorization, add_write_scope, prove_controls, subject_inputs, subject_rows,
)


STRONG_BOUNDARY = re.compile(r'[；;。！？!?\n]')
WEAK_BOUNDARY = re.compile(r'[，,、]')
EDGE_MARKS = ' \t\r\n「」『』“”‘’；;。！？!?，,、'


def evidence_clauses(text, subjects, values):
    """Find a subject-bounded region using structural punctuation and candidate mentions."""
    offsets = sorted((span(text, subject), subject) for subject in subjects)
    splits = [0]
    for ((_, end), _), ((begin, _), _) in zip(offsets, offsets[1:]):
        gap = text[end:begin]
        boundaries = list(STRONG_BOUNDARY.finditer(gap)) or list(WEAK_BOUNDARY.finditer(gap))
        splits.append(end + boundaries[-1].end() if boundaries else None)
    splits.append(len(text))
    clauses = {}
    for ((begin, _), subject), left, right in zip(offsets, splits[:-1], splits[1:], strict=True):
        if left is None or right is None:
            clauses[subject] = text
            continue
        # The turn path retains framing. A leading comma fragment with a candidate value
        # may instead bind the same subject and must stay with its local evidence.
        prefix = list(WEAK_BOUNDARY.finditer(text[left:begin]))
        if prefix:
            cut = left + prefix[-1].end()
            if not any(value in text[left:cut] for value in values):
                left = cut
        region = text[left:right].strip(EDGE_MARKS)
        if not region or region.count(subject) != 1:
            raise ValueError('Subject was lost at its clause boundary')
        clauses[subject] = region
    return tuple(clauses[subject] for subject in subjects)


def evidence_catalog(cases):
    catalog = {}
    for case in cases:
        for turn in case['turns']:
            text = turn['text']
            for relation, (subjects, values) in enumerate(atoms(text, case), start=1):
                if subjects and values:
                    catalog[text, relation, subjects] = evidence_clauses(text, subjects, values)
    return catalog


def encode_group(extractor, cases, catalog):
    turns = list(dict.fromkeys(turn['text'] for case in cases for turn in case['turns']))
    inputs = list(dict.fromkeys(turns + [part for parts in catalog.values() for part in parts]))
    encoded = extractor(inputs)
    return {value: encoded[i, :len(value)].float() for i, value in enumerate(inputs)}


def local_subject_rows(rows, cache, catalog):
    result = {}
    for entry, row in rows.items():
        _, relation, subjects = entry
        targets = row[-1]
        features = [subject_inputs(clause, (subject,), relation, cache[clause])
                    for subject, clause in zip(subjects, catalog[entry], strict=True)]
        result[entry] = (*[torch.cat(column) for column in zip(*features, strict=True)], targets)
    return result


def turn_input(sequence):
    return torch.cat((sequence.mean(0), sequence[-1]))


def turn_training(cases, rows, cache):
    texts = {turn['text']: 0 for case in cases for turn in case['turns']}
    for (text, _, _), row in rows.items():
        texts[text] = max(texts[text], int(row[-1].max()))
    return torch.stack([turn_input(cache[text]) for text in texts]), torch.tensor(list(texts.values()))


def paired_clause_invariance(cases, catalog):
    variants = {}
    for case in cases:
        scene, owner, flip = case['pair']
        for turn in case['turns']:
            if turn['condition'] not in ('paired_number','paired_assignment'):
                continue
            kind = turn['type']
            subjects, _ = atoms(turn['text'], case)[kind - 1]
            parts = catalog[turn['text'], kind, subjects]
            variants.setdefault((scene, owner, turn['condition']), {})[flip] = dict(zip(subjects, parts, strict=True))
    return {
        'cases': len(variants),
        'identical_fragments': sum(choices[False] == choices[True] for choices in variants.values()),
    }


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    base_paths = (args.checkpoint, args.layer22 / 'attention.pt', *(MODEL / name for name in FILES))
    code = (Path(__file__), Path('scripts/audit_spora_scoped_revision.py'),
            Path('scripts/audit_spora_relation_updates.py'), Path('scripts/train_spora_subject_authorization.py'),
            Path('scripts/train_spora_paired_authorization.py'), Path('scripts/audit_spora_revision_span_evidence.py'),
            Path('scripts/audit_spora_stateful_revision.py'), Path('spora/research_relation_updates.py'),
            Path('spora/research_relation_chain.py'))
    paths = (*base_paths, args.layer22 / 'comparison.json', *code, args.update / 'gate.pt',
             args.update / 'result.json', args.paired / 'subject-authorization-balanced.pt', args.paired / 'result.json')
    sources = {path: digest(path) for path in paths}
    gate_pack = verified_weights(args.update, 'gate.pt', sources)
    prior_pack = verified_weights(args.paired, 'subject-authorization-balanced.pt', sources)
    for pack in (gate_pack, prior_pack):
        supplied = {Path(p).resolve(): sha for p, sha in pack['sources'].items()}
        if any(supplied.get(p.resolve()) != sources[p] for p in base_paths):
            raise ValueError('A frozen head was trained with different weights')
    tokenizer, base, model, runtime, identity, layers = load_frozen_study(
        args.checkpoint, args.layer22, sources, (gate_pack, prior_pack)
    )
    width = base.config.hidden_size
    gate = RelationTurnGate(width)
    writer = RelationBinding(width)
    previous = SubjectAuthorization(width)
    for module, weights in ((gate, gate_pack['weights']), (writer, gate_pack['candidate_writer']),
                            (previous, prior_pack['weights'])):
        module.load_state_dict(weights, strict=True)
        module.eval().requires_grad_(False)

    groups = study_groups()
    layout = {name: evidence_catalog(cases) for name, cases in groups.items()}
    extractor = FrozenTurnFeatures(model, tokenizer, depth=23, single_sequence=True)
    with using(layers, 'recurrent'):
        hidden = {name: encode_group(extractor, cases, layout[name]) for name, cases in groups.items()}
    print('features', {name: len(cache) for name, cache in hidden.items()}, flush=True)

    head = SubjectAuthorization(width)
    frame_head = RevisionMode(width)
    train = subject_rows(groups['train'], hidden['train'])
    local_train = local_subject_rows(train, hidden['train'], layout['train'])
    supported = [row for row in local_train.values() if row[-1].ne(KEEP).any()]
    local_training = tuple(torch.cat(column) for column in zip(*supported, strict=True))
    frame_training = turn_training(groups['train'], train, hidden['train'])
    traces = {'local': fit(head, local_training), 'frame': fit(frame_head, frame_training)}
    head.eval().requires_grad_(False)
    frame_head.eval().requires_grad_(False)

    @torch.inference_mode()
    def probabilities(group):
        cases, cache = groups[group], hidden[group]
        full = subject_rows(cases, cache)
        local = local_subject_rows(full, cache, layout[group])
        local_scores = {key: head(*features).softmax(-1)[:, REGISTER:].sum(-1)
                        for key, (*features, _) in local.items()}
        whole_scores = {text: float(frame_head(turn_input(cache[text])).softmax(-1)[REGISTER:].sum())
                        for text in {key[0] for key in full}}
        flags = selected_routes(gate, gate_pack['cutoff'], cases, cache)
        return full, local_scores, whole_scores, flags

    def decisions(local, frame, cuts):
        local_cutoff, frame_cutoff = cuts
        return {key: value.ge(local_cutoff) & (frame[key[0]] >= frame_cutoff) for key, value in local.items()}

    dev_rows, dev_local, dev_frame, dev_flags = probabilities('calibration')
    cuts = (.35, .45, .55, .65, .75, .85)
    calibration = {}
    for name, frame_cuts in (('clause_only', (0.,)), ('clause_with_turn', cuts)):
        summaries = {}
        for local_cutoff in cuts:
            for frame_cutoff in frame_cuts:
                cutoffs = local_cutoff, frame_cutoff
                masks = decisions(dev_local, dev_frame, cutoffs)
                summaries[cutoffs] = measure_calibration(groups['calibration'], iter(dev_flags), dev_rows, masks)
        calibration[name] = summaries

    def rank(scores):
        return -scores['initial_missed'], -2 * scores['false_writes'] - scores['missed'], -scores['false_writes']

    chosen = {name: max(ranks, key=lambda t: (*rank(ranks[t]), *t)) for name, ranks in calibration.items()}
    output = args.output / 'clause-authorization.pt'
    atomic_save({'local': head.state_dict(), 'frame': frame_head.state_dict(), 'cutoffs': chosen,
                 'sources': {str(p): sha for p, sha in sources.items()}, 'individual_sha256': identity}, output)
    verified = torch.load(output, map_location='cpu', weights_only=True)
    head.load_state_dict(verified['local'], strict=True)
    frame_head.load_state_dict(verified['frame'], strict=True)
    print('selected', chosen, {name: calibration[name][cut] for name, cut in chosen.items()}, flush=True)

    log = json.loads((args.paired / 'result.json').read_text(encoding='utf-8'))['splits']
    table = base.get_input_embeddings().weight.detach()[:, ::24].float().cpu().contiguous()
    read_banks = partial(bank_records, tokenizer=tokenizer)
    results = {}
    with torch.inference_mode():
        for group in ('held', 'fresh', 'challenge', 'joint', 'new', 'paired'):
            rows, local, frame, routes = probabilities(group)
            cases, cache = groups[group], hidden[group]
            previous_cutoff = prior_pack['cutoffs']['all_rows']
            masks = {'prior': {key: predict_mask('all_rows', previous(*features).softmax(-1), previous_cutoff)
                               for key, (*features, _) in rows.items()},
                     **{name: decisions(local, frame, cutoff) for name, cutoff in chosen.items()}}

            def pick(admission, text, relation, subjects, values, operands, hidden):
                scores = writer(*(value.unsqueeze(0) for value in operands))[0]
                chosen_rows = admission[text, relation, subjects]
                return scores.masked_fill(~chosen_rows.unsqueeze(-1), -torch.inf)

            arms = {}
            for name in ('baseline', *masks):
                policy = None if name == 'baseline' else partial(pick, masks[name])
                result = replay(cases, cache, routes, writer, table, tokenizer, span_policy=policy,
                                allow_partial=policy is not None, inspect_banks=read_banks)
                arms[name] = add_write_scope(cases, summarize(cases, result))
                if group == 'paired':
                    arms[name]['paired'] = paired_scores(cases, arms[name])
            prove_controls(arms['baseline'], log[group]['baseline'])
            prove_controls(arms['prior'], log[group]['all_rows'])
            results[group] = arms
            print(group, {name: arm['summary'] for name, arm in arms.items()}, flush=True)
    if frozen_digest(runtime.organism, runtime.state) != identity or any(digest(p) != h for p, h in sources.items()):
        raise ValueError('Frozen sources or the individual changed')
    store_json(args.output / 'result.json', {
        'splits': results, 'chosen': chosen, 'calibration': {
            name: {f'{a}/{b}': value for (a, b), value in ranks.items()} for name, ranks in calibration.items()
        }, 'trace': traces, 'fragment_invariance': paired_clause_invariance(groups['paired'], layout['paired']),
        'local_training_counts': local_training[-1].bincount(minlength=3).tolist(),
        'turn_training_counts': frame_training[-1].bincount(minlength=3).tolist(),
        'sources': {str(p): sha for p, sha in sources.items()}, 'individual_sha256': identity,
        'weights_sha256': digest(output), 'seconds': perf_counter() - start,
        'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'layer22', 'update', 'paired', 'output'):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())
