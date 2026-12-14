"""Train a scoped Chinese evidence writer and replay it through condition replies."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_evidence_qualification import decide, encode
from scripts.audit_spora_layer24_opening_window import (
    FILES, MODEL, POSITIONS, AutoTokenizer, digest, extend_positions, frozen_digest,
    load_full_streamed, load_integrated_runtime, load_recurrent_replacements, store_json, torch, using,
)
from scripts.spora_condition_flow_examples import CASES, labeled_inputs
from scripts.train_spora_condition_reply import passed, reply_for
from spora.language_training import atomic_save
from spora.research_condition_flow import ConditionRegistry, NO_UPDATE, ScopedConditionReadout, write_assessments
from spora.research_condition_reply import ConditionReplyBridge
from spora.research_evidence_qualification import AssessedConditionState, Assessment, EvidenceQualificationHead
from torch.nn import functional as F


SEED = 261128


def collect():
    rows = labeled_inputs()
    flows = {}
    for case in CASES:
        registry = ConditionRegistry(case['names'], case['fields'])
        events = []
        if registry.address(case['query']) != (0, 0):
            raise ValueError('The fixed response query must resolve its own target')
        for turn, (tick, text, expected) in enumerate(case['turns']):
            labels = {(name, field): int(label) for name, field, label in expected}
            scoped = registry.clauses(text)
            if labels.keys() - {item.address for item in scoped}:
                raise ValueError('A reference event has no explicit address')
            indices = []
            for item in scoped:
                indices.append(len(rows))
                rows.append({'split': 'test', **asdict(item), 'label': labels.get(item.address, NO_UPDATE),
                             'reference': f'{case["name"]}/{turn}/{len(indices)}'})
            events.append((tick, text, indices, tuple(labels.items())))
        flows[case['name']] = (registry, case['query'], events)
    return rows, flows


def load_legacy(width, paths):
    heads = []
    for path in paths:
        head = EvidenceQualificationHead(width)
        head.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        heads.append(head.eval().requires_grad_(False))
    return heads


def head_probabilities(head, features):
    if head.event is None:
        return head(features).softmax(-1)
    event, status = head.evidence(features)
    present = event.sigmoid().unsqueeze(-1)
    return torch.cat((status.softmax(-1) * present, 1. - present), dim=-1)


def fit(rows, features, legacy, path, *, factored=False):
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(SEED)
    head = ScopedConditionReadout(features.shape[-1], factored=factored)
    head.shared.load_state_dict(legacy.shared.state_dict())
    labels = torch.tensor([row['label'] for row in rows])
    train = torch.tensor([i for i, row in enumerate(rows) if row['split'] == 'train'])
    groups = [train[labels[train] == label] for label in range(NO_UPDATE + 1)]
    optimizer = torch.optim.AdamW(head.parameters(), lr=.004, weight_decay=.04)
    for _ in range(160):
        batch = torch.cat([group[torch.randint(len(group), (6,), generator=generator)] for group in groups])
        targets = labels[batch]
        if factored:
            event, status = head.evidence(features[batch])
            present = targets != NO_UPDATE
            loss = F.binary_cross_entropy_with_logits(event, present.float())
            loss = loss + F.cross_entropy(status[present], targets[present])
        else:
            loss = F.cross_entropy(head(features[batch]), targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    atomic_save(head.state_dict(), path)
    restored = ScopedConditionReadout(features.shape[-1], factored=factored)
    restored.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    with torch.inference_mode():
        probs = head_probabilities(restored, features)
        if not torch.equal(probs, head_probabilities(head, features)):
            raise ValueError('The fitted writer differs after reloading')
    print('Fitted and reloaded evidence writer', flush=True)
    return probs


def predict(probabilities, minimum):
    confidence, label = probabilities.max(-1)
    return label.masked_fill(confidence < minimum, NO_UPDATE)


def select_cut(rows, probabilities):
    selected = [i for i, row in enumerate(rows) if row['split'] == 'validation']
    target = torch.tensor([rows[i]['label'] for i in selected])
    control = probabilities[selected]
    options = sorted({0., 1., *(float(value) for value in control.max(-1).values)})

    def grade(minimum):
        guess = predict(control, minimum)
        unsafe = (guess == Assessment.VERIFIED) & (target != Assessment.VERIFIED)
        false_writes = (guess != NO_UPDATE) & (target == NO_UPDATE)
        return -int(unsafe.sum()), -int(false_writes.sum()), int((guess == target).sum()), -minimum

    return max(options, key=grade)


def factor_confidence(probabilities):
    event = probabilities[:, :NO_UPDATE].sum(-1)
    best, label = probabilities[:, :NO_UPDATE].max(-1)
    return event, best / event.clamp_min(1e-8), label


def factor_predict(probabilities, event_minimum, status_minimum):
    event, confidence, label = factor_confidence(probabilities)
    unresolved = label.masked_fill(confidence < status_minimum, Assessment.UNVERIFIED)
    return unresolved.masked_fill(event < event_minimum, NO_UPDATE)


def select_factor_cuts(rows, probabilities):
    selected = [i for i, row in enumerate(rows) if row['split'] == 'validation']
    truth = torch.tensor([rows[i]['label'] for i in selected])
    control = probabilities[selected]
    events, polarities, _ = factor_confidence(control)
    choices = [(a, b) for a in sorted({0., 1., *events.tolist()})
               for b in sorted({0., 1., *polarities.tolist()})]

    def grade(cuts):
        guessed = factor_predict(control, *cuts)
        true_block = (truth != NO_UPDATE) & (truth != Assessment.VERIFIED)
        false_approval = (guessed == Assessment.VERIFIED) & (truth != Assessment.VERIFIED)
        stale_approval = true_block & (guessed == NO_UPDATE)
        semantic = int((guessed == truth).sum())
        neutrality = int(((truth == NO_UPDATE) & (guessed == NO_UPDATE)).sum())
        return -int((false_approval | stale_approval).sum()), semantic, neutrality, cuts

    return max(choices, key=grade)


def classify(rows, guesses, probabilities):
    found = []
    for row, guess, values in zip(rows, guesses.tolist(), probabilities.tolist(), strict=True):
        if row['split'] != 'train':
            found.append({**row, 'predicted': guess, 'probabilities': values})
    return found


def replay(decoder, tokenizer, bridge, flow, rows, guesses, generation_cache):
    registry, question, events = flow
    args = len(registry.names), len(registry.fields)
    state = AssessedConditionState(*args)
    reference = AssessedConditionState(*args)
    query_address = registry.address(question)
    steps = []
    for tick, text, indices, expected in events:
        written = write_assessments(state, ((rows[i]['address'], int(guesses[i])) for i in indices), tick)
        correct_written = write_assessments(reference, expected, tick)
        assessment = bridge.read(state, query_address)
        target = bridge.read(reference, query_address)
        key = question, assessment
        if key not in generation_cache:
            generation_cache[key] = reply_for(decoder, tokenizer, bridge, state, query_address, question)
        answer = generation_cache[key]
        steps.append({
            'tick': tick, 'observation': text, 'clauses': indices,
            'written': [[*address, label.name] for address, label in written.items()],
            'expected_writes': [[*address, label.name] for address, label in correct_written.items()],
            'assessment': assessment.name, 'target': target.name, 'answer': answer,
            'write_matches': written == correct_written, 'target_matches': assessment == target,
            'state_matches': all(torch.equal(a, b) for a, b in zip(state.buffers(), reference.buffers(), strict=True)),
            'reply_matches': passed(answer, target),
            'false_permission': target != Assessment.VERIFIED and '可以' == answer['answer'].rstrip('。'),
        })
    return steps, state.state_dict()


def summarize(details, trials):
    steps = [step for record in trials.values() for step in record]
    metrics = ('write_matches', 'target_matches', 'state_matches', 'reply_matches', 'false_permission')
    errors = [row for row in details if row['split'] == 'test' and row['predicted'] != row['label']]
    return {**{metric: sum(step[metric] for step in steps) for metric in metrics},
            'steps': len(steps), 'clause_errors': len(errors),
            'clauses': sum(row['split'] == 'test' for row in details),
            'all_replies': sum(all(step['reply_matches'] for step in record) for record in trials.values())}


def main(args):
    start = perf_counter()
    torch.set_num_threads(2)
    rows, flows = collect()
    model_files = (args.checkpoint, *(MODEL / name for name in FILES),
                   *(args.layer22 / name for name in ('comparison.json', 'attention.pt')))
    bridge_weight = args.bridge / 'bridge-position_control.pt'
    prior_bridge = args.bridge / 'result.json'
    prior_evidence = args.evidence / 'result.json'
    bridge_report = json.loads(prior_bridge.read_text(encoding='utf-8'))
    legacy_report = json.loads(prior_evidence.read_text(encoding='utf-8'))
    legacy_files = [args.evidence / name for name in legacy_report['heads'] if name.startswith('direct_scoped-')]
    paths = (*model_files, bridge_weight, prior_bridge, prior_evidence, *legacy_files, Path(__file__),
             Path('scripts/spora_condition_flow_examples.py'), Path('spora/research_condition_flow.py'),
             Path('spora/research_condition_reply.py'), Path('scripts/audit_spora_evidence_qualification.py'))
    sources = {path: digest(path) for path in paths}
    if not legacy_files or any(sources[path] != legacy_report['heads'][path.name] for path in legacy_files):
        raise ValueError('The older evidence heads differ from their report')
    if sources[bridge_weight] != bridge_report['weights_sha256']:
        raise ValueError('The condition reply bridge differs from its report')
    original = {Path(path).resolve(): sha for path, sha in bridge_report['sources'].items()}
    if any(original.get(path.resolve()) != sources[path]
           for path in (*model_files, Path('spora/research_condition_reply.py'))):
        raise ValueError('The selected bridge used different layer code or model weights')
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    layers = load_recurrent_replacements(decoder, (args.layer22,), sources[args.checkpoint])
    if tuple(layers) != (22,):
        raise ValueError('The phase-scoped bridge expects the single layer-22 version')
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != bridge_report['individual_sha256'] or identity != legacy_report['individual_sha256']:
        raise ValueError('Evidence or reply checkpoint belongs to another individual')
    saved = torch.load(bridge_weight, map_location='cpu', weights_only=True)
    bridge = ConditionReplyBridge(base.config.hidden_size, use_query=saved['use_query'],
                                  positions=saved['positions']).to(base.device)
    bridge.load_state_dict(saved['weights'])
    bridge.eval().requires_grad_(False)
    base.lm_head.to(base.device)
    with using(layers, 'recurrent'):
        _, scoped = encode(base, tokenizer, rows)
        legacy = load_legacy(scoped.shape[-1], legacy_files)
        with torch.inference_mode():
            legacy_prob = torch.stack([head(scoped)[0].softmax(-1) for head in legacy]).mean(0)
        trained_path = args.output / 'writer.pt'
        probs = fit(rows, scoped, legacy[0], trained_path)
        cutoff = select_cut(rows, probs)
        observations = {
            'legacy': (decide(legacy_prob, legacy_report['arms']['direct_scoped']['cut']), legacy_prob),
            'oracle': (torch.tensor([row['label'] for row in rows]), F.one_hot(
                torch.tensor([row['label'] for row in rows]), NO_UPDATE + 1)),
            'trained_raw': (predict(probs, 0.), probs),
            'trained_calibrated': (predict(probs, cutoff), probs),
        }
        factor_cuts = None
        if args.factored:
            factored_path = args.output / 'writer-factored.pt'
            factor_probs = fit(rows, scoped, legacy[0], factored_path, factored=True)
            factor_cuts = select_factor_cuts(rows, factor_probs)
            observations['factored_raw'] = predict(factor_probs, 0.), factor_probs
            observations['factored_freshness'] = factor_predict(factor_probs, *factor_cuts), factor_probs
        results, snapshots, generated = {}, {}, {}
        with torch.inference_mode():
            for name, (guesses, probabilities) in observations.items():
                details = classify(rows, guesses, probabilities)
                trials, states = {}, {}
                for case, flow in flows.items():
                    trials[case], states[case] = replay(decoder, tokenizer, bridge, flow, rows, guesses, generated)
                results[name] = {'summary': summarize(details, trials), 'rows': details, 'trials': trials}
                snapshots[name] = states
                store_json(args.output / f'{name}.json', results[name])
                print(name, results[name]['summary'], flush=True)
    path = args.output / 'states.pt'
    atomic_save(snapshots, path)
    loaded = torch.load(path, map_location='cpu', weights_only=True)
    for name, cases in snapshots.items():
        for case, buffers in cases.items():
            if any(not torch.equal(value, loaded[name][case][field]) for field, value in buffers.items()):
                raise ValueError('A state snapshot changed after reloading')
    if identity != frozen_digest(runtime.organism, runtime.state) or any(
            digest(path) != sha for path, sha in sources.items()):
        raise ValueError('A protected source or the original individual changed')
    store_json(args.output / 'result.json', {
        'summary': {key: data['summary'] for key, data in results.items()},
        'cutoff': cutoff, 'factor_cuts': factor_cuts,
        'generated_replies': len(generated), 'individual_sha256': identity,
        'training_clauses': sum(row['split'] == 'train' for row in rows),
        'calibration_clauses': sum(row['split'] == 'validation' for row in rows),
        'sources': {str(path): sha for path, sha in sources.items()}, 'writer_sha256': digest(trained_path),
        'factored_writer_sha256': digest(factored_path) if args.factored else None,
        'seconds': perf_counter() - start, 'peak_cuda_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'layer22', 'bridge', 'evidence', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--factored', action='store_true')
    main(parser.parse_args())
