"""Compare gradual and direct migration while training only the third recurrent layer."""

import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter

from torch.nn import functional as F

from scripts.audit_spora_chat_backbones import FILES
from scripts.audit_spora_hybrid_language_likelihood import cases, score
from scripts.audit_spora_third_recurrent_gate import POSITIONS, TARGET, third_attention
from scripts.benchmark_spora_recurrent_dialogue import (
    MODEL, SOURCE, AutoTokenizer, extend_positions, frozen_digest, load_full_streamed, load_integrated_runtime,
    recall_prompts, run_dialogue, torch, using,
)
from scripts.train_qwen_counterfactual_reply_20261122 import HELD, evaluate, records
from scripts.train_spora_hybrid_hidden_recovery import LOSS_SCALE, answer_loss, field_hidden_loss, forward
from scripts.train_spora_recurrent_counterfactual import (
    CORPUS, DATA, MANIFEST, SEED, checkpoint_layers, dialogue_data, save_training, sha, store_json, training_pairs,
)
from spora.research_gated_recurrent_attention import GatedRecurrentAttention
from spora.research_recurrent_decode import load_recurrent_replacements


SCHEDULES = {'direct': (1.,) * 24, 'gradual': (.25,) * 8 + (.5,) * 8 + (1.,) * 8}
KL_WEIGHT, HIDDEN_WEIGHT = .35, .15
LENGTH_GROUPS = 4


def schedule_pairs(pairs):
    rng = Random(SEED)
    groups = [list(range(offset, len(pairs), LENGTH_GROUPS)) for offset in range(LENGTH_GROUPS)]
    for group in groups:
        rng.shuffle(group)
    longest = max(groups[-1], key=lambda i: max(len(arm[0]) for arm in pairs[i]))
    groups[-1].remove(longest)
    groups[-1].insert(0, longest)
    # Each four-step cycle sees all four amount-of-distraction settings.
    order = [index for group in zip(*(items[:6] for items in reversed(groups)), strict=True) for index in group]
    if len(order) != len(SCHEDULES['direct']) or len(order) != len(set(order)):
        raise ValueError('Expected 24 distinct, balanced training pairs')
    return order


@torch.no_grad()
def prepare_teacher(decoder, pairs):
    targets = []
    for pair in pairs:
        rows = []
        for ids, answer, *_ in pair:
            logits, capture = forward(decoder, ids, len(answer), (TARGET,))
            rows.append((logits.cpu(), capture[TARGET].cpu()))
        targets.append(rows)
    return targets


def losses(decoder, arm, reference):
    ids, answer, difference, foil, fields = arm
    logits, capture = forward(decoder, ids, len(answer), (TARGET,))
    expected_logits, expected_hidden = reference
    ce = answer_loss(logits, answer, difference, foil)
    kl = F.kl_div(logits.float().log_softmax(-1), expected_logits.to(logits.device).float().softmax(-1),
                  reduction='batchmean')
    hidden = field_hidden_loss(capture[TARGET], expected_hidden, len(answer), fields)
    return ce, kl, hidden


def fit(decoder, model, target, pairs, teacher, schedule, learning_rate):
    block, branch = target
    gate = GatedRecurrentAttention(block.self_attn, branch, model.config).eval().requires_grad_(False)
    branch.batched_training = True
    parameters = list(branch.core.train().requires_grad_(True).parameters())
    if any(parameter.dtype != torch.float32 for parameter in parameters):
        raise ValueError('Scaled backward needs FP32 recurrent parameters')
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.)
    expected = {id(parameter) for parameter in parameters}
    trace = []
    try:
        with checkpoint_layers(decoder, TARGET + 1):
            for step, (pair, targets, fraction) in enumerate(zip(pairs, teacher, schedule, strict=True), 1):
                optimizer.zero_grad(set_to_none=True)
                observations = []
                with third_attention(block, branch, gate, fraction) as active_gate:
                    if {id(parameter) for parameter in decoder.parameters() if parameter.requires_grad} != expected:
                        raise RuntimeError('Expected only the third recurrent core to be trainable')
                    for arm, reference in zip(pair, targets, strict=True):
                        if active_gate is None:
                            values = losses(decoder, arm, reference)
                        else:
                            with active_gate.session(unmasked_is_unpadded_causal=True):
                                values = losses(decoder, arm, reference)
                        ce, kl, hidden = values
                        objective = ce + KL_WEIGHT * kl + HIDDEN_WEIGHT * hidden
                        (objective * (.5 * LOSS_SCALE)).backward()
                        observations.append(tuple(float(value.detach()) for value in values))
                for parameter in parameters:
                    if parameter.grad is not None:
                        parameter.grad.div_(LOSS_SCALE)
                norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
                if not float(norm) > 0.:
                    raise ValueError('The recurrent branch received no gradient')
                optimizer.step()
                record = dict(step=step, fraction=fraction, input_tokens=[len(arm[0]) for arm in pair],
                              completion_tokens=[len(arm[1]) for arm in pair], gradient=float(norm))
                record.update({key: sum(row[index] for row in observations) / len(observations)
                               for index, key in enumerate(('answer_loss', 'kl', 'field_hidden'))})
                trace.append(record)
                if step == 1 or step % 4 == 0:
                    print('Training', record, flush=True)
    finally:
        branch.core.eval().requires_grad_(False)
    return trace


def read_reference(path, sources, args, identity):
    reference = json.loads(path.read_text(encoding='utf-8'))
    recorded = {Path(name).resolve(): digest for name, digest in reference['sources'].items()}
    required = [SOURCE, args.checkpoint, *(MODEL / name for name in FILES),
                *(folder / name for folder in args.candidates for name in ('attention.pt', 'comparison.json'))]
    if (reference['individual_sha256'] != identity or reference['main_layers'] != [19, 22]
            or reference['target'] != TARGET
            or any(recorded.get(path.resolve()) != sources[str(path.resolve())] for path in required)):
        raise ValueError('The baseline used a different model, memory state or evaluation data')
    return reference


def train(args, model, decoder, tokenizer, runtime, sources, identity):
    stamp = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    curriculum = json.loads(DATA.read_text(encoding='utf-8'))
    scenarios = dialogue_data(curriculum, held=False, count=16)
    source = json.loads(SOURCE.read_text(encoding='utf-8'))
    if {item['question'] for item in scenarios} & {item['question'] for item in source['recall']}:
        raise ValueError('A held question was found in the training partition')
    pairs = training_pairs(tokenizer, curriculum, scenarios, field_weight=1.)
    order = schedule_pairs(pairs)
    selected = [pairs[index] for index in order]
    checkpoint_sha = sources[str(args.checkpoint.resolve())]
    existing = load_recurrent_replacements(decoder, args.candidates[:2], checkpoint_sha)
    if tuple(existing) != (19, 22):
        raise ValueError('Expected the two frozen recurrent layers')
    frozen_cores = {index: {name: value.detach().cpu().clone() for name, value in branch.core.state_dict().items()}
                    for index, (_, branch) in existing.items()}
    results = {}
    with using(existing, 'recurrent'):
        teacher = prepare_teacher(decoder, selected)
        print(f'Two-layer teacher scored {len(selected)} counterfactual pairs', flush=True)
        for name, schedule in SCHEDULES.items():
            output = args.output / name
            output.mkdir()
            target = load_recurrent_replacements(decoder, args.candidates[2:], checkpoint_sha)
            if tuple(target) != (TARGET,):
                raise ValueError('Expected the existing layer 24 candidate')
            print(f'Fitting {name}', flush=True)
            torch.cuda.reset_peak_memory_stats()
            trace = fit(decoder, model, target[TARGET], selected, teacher, schedule, args.learning_rate)
            peak = torch.cuda.max_memory_allocated()
            opts = argparse.Namespace(output=output, steps=len(selected), learning_rate=args.learning_rate,
                                      field_weight=HIDDEN_WEIGHT, segment_supervision=False)
            results[name] = save_training(opts, target, sources, checkpoint_sha, identity, trace, len(selected), peak)
            del target
            torch.cuda.empty_cache()
    for index, (_, branch) in existing.items():
        if not all(torch.equal(value.cpu(), frozen_cores[index][name]) for name, value in branch.core.state_dict().items()):
            raise ValueError(f'Frozen recurrent layer {index} was modified')
    if identity != frozen_digest(runtime.organism, runtime.state):
        raise ValueError('The individual changed during training')
    report = {'arms': results, 'order': order, 'teacher_layers': [19, 22], 'target_layer': TARGET,
              'sources': sources, 'individual_sha256': identity, 'seconds': perf_counter() - stamp,
              'kl_weight': KL_WEIGHT, 'hidden_weight': HIDDEN_WEIGHT, 'loss_scale': LOSS_SCALE}
    return report


def evaluate_reloaded(args, decoder, tokenizer, runtime, sources, identity, reference):
    started = perf_counter()
    fit_report = json.loads((args.output / 'training.json').read_text(encoding='utf-8'))
    if fit_report['sources'] != sources or fit_report['individual_sha256'] != identity:
        raise ValueError('Training inputs, source code or individual changed before reload')
    checkpoint_sha = sources[str(args.checkpoint.resolve())]
    source = json.loads(SOURCE.read_text(encoding='utf-8'))
    prompts = recall_prompts(tokenizer, source, extended=True)
    language = cases(args.crosswoz, tokenizer, 24)
    memory = records(runtime.organism, HELD)
    results = {}
    for name in ('two_layers', 'three_layers', *SCHEDULES):
        if name in ('two_layers', 'three_layers'):
            baseline = reference['arms'][name]
            paths = args.candidates[:2] if name == 'two_layers' else args.candidates
        else:
            baseline = None
            path = args.output / name / f'layer-{TARGET}'
            if sha(path / 'attention.pt') != fit_report['arms'][name]['candidate_hashes'][str(TARGET)]:
                raise ValueError(f'Candidate weight digest differs from training for {name}')
            paths = [*args.candidates[:2], path]
        active = load_recurrent_replacements(decoder, paths, checkpoint_sha)
        with using(active, 'recurrent'):
            held = score(decoder, language)
            if baseline is None:
                dialogue = run_dialogue(decoder, tokenizer, prompts, source['open'])
                persistent = evaluate(decoder, tokenizer, runtime.organism, memory)
            else:
                dialogue, persistent = baseline['dialogue'], baseline['memory']
        results[name] = {'language': held, 'dialogue': dialogue, 'memory': persistent,
                         'baseline_generation_from_reference': baseline is not None}
        print(name, f"NLL {held['mean_nll']:.4f}", dialogue['recall_passed'],
              'open', dialogue['open_turns_passed'], 'memory', persistent['summary']['exact'], flush=True)
        del active
    return {'arms': results, 'individual_sha256': identity, 'seconds': perf_counter() - started,
            'reference': str(args.reference.resolve()), 'training': fit_report}


def main(args):
    if args.evaluate and (args.output / 'result.json').exists():
        raise FileExistsError(args.output / 'result.json')
    if not args.evaluate and args.output.exists():
        raise FileExistsError(args.output)
    root = Path(__file__).resolve().parents[1]
    code = [Path(__file__), Path(__file__).with_name('audit_spora_third_recurrent_gate.py'),
            root / 'spora/research_gated_recurrent_attention.py']
    paths = (*code, SOURCE, DATA, CORPUS, MANIFEST, args.reference, args.crosswoz, args.checkpoint,
             *(MODEL / name for name in FILES),
             *(folder / name for folder in args.candidates for name in ('attention.pt', 'comparison.json')))
    sources = {str(path.resolve()): sha(path) for path in paths}
    if json.loads(MANIFEST.read_text(encoding='utf-8'))['files'][CORPUS.name] != sources[str(CORPUS.resolve())]:
        raise ValueError('Training corpus digest differs from its manifest')
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(stage_output_projection=True)
    rotary = model.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, model, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    model.lm_head.to(model.device)
    identity = frozen_digest(runtime.organism, runtime.state)
    reference = read_reference(args.reference, sources, args, identity)
    if args.evaluate:
        report = evaluate_reloaded(args, decoder, tokenizer, runtime, sources, identity, reference)
        filename = 'result.json'
    else:
        report = train(args, model, decoder, tokenizer, runtime, sources, identity)
        filename = 'training.json'
    if (frozen_digest(runtime.organism, runtime.state) != identity
            or any(sha(Path(path)) != digest for path, digest in sources.items())):
        raise ValueError('An input or the original individual changed')
    store_json(args.output / filename, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('crosswoz', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('candidates', nargs=3, type=Path)
    parser.add_argument('--learning-rate', type=float, default=.0005)
    parser.add_argument('--evaluate', action='store_true')
    arguments = parser.parse_args()
    if not 0. < arguments.learning_rate <= .01:
        parser.error('Learning rate must be in (0, .01]')
    main(arguments)
