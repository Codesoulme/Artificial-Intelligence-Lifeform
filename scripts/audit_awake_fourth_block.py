"""Fit or compare native blocks with the existing migrated layers frozen."""

import argparse
import math
import time
from pathlib import Path

from audit_awake_block_components import fit_norm
from audit_awake_gelu_initialization import fit_readout, initialize_from_projections
from audit_awake_multiturn_layers import ceval_questions, conversation, encode, score_ceval, score_memory
from audit_awake_native_block import assemble, capture, fit, local_error
from audit_awake_native_holdout import CASES, FRESH_MEMORY, MEMORY, SUBJECTS
from audit_awake_native_interpolation import count_switches, paired_states
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from spora.language_training import atomic_save
from spora.pretrained_attention import AbsoluteAttention
from spora.structure_transfer import load_native_block
from train_awake_absolute_attention import capture as capture_attention
from train_awake_absolute_attention import fit_attention, relative_error as attention_error, replay_requests
from train_awake_dialogue_recovery import CORPUS, dialogue_cases
from train_awake_feedforward_replay import collect_replay, fit as fit_feedforward, paired_targets
from train_awake_native_outputs import cache_language_targets, cache_name_targets, cache_routing_targets, train
from train_awake_partial_layer import TRAIN_FILES, collect, corpus, relative_mse
from train_awake_replacement_replay import generate, load_layer_pair


INDEX = 24
SIXTH_BLOCK_LAYERS = (15, 25, 27)
SEVENTH_BLOCK_LAYERS = (25, 26)
ADDITIONAL_MEMORY = ((29, '许洲', 3, 0), (30, '苏苒', 0, 5), (31, '夏宜', 6, 2))
TRAIN_HISTORY = ((5, '明珂', 3, 6), (6, '茹川', 2, 0), (7, '洛源', 3, 7), (8, '青洵', 2, 5))


def history_training_pairs(organism, tokenizer):
    states = paired_states(organism, TRAIN_HISTORY, offset=1)
    prompts = [encode(tokenizer, [dict(role='user', content=f'更正以前，{name}选的饮品是什么？')])
               for _, name, _, _ in TRAIN_HISTORY]
    return tuple([(prompt, kwargs, value)
                  for prompt, (_, value, kwargs, _) in zip(prompts, state[1::2], strict=True)]
                 for state in states)


def initialize(decoder, tokenizer, teacher, texts, replay, feedforward_steps):
    training, held = texts[8:], texts[:8]
    norms = []
    for reference in (teacher.input_layernorm, teacher.post_attention_layernorm):
        features, targets = collect(decoder, tokenizer, training, reference)
        norms.append(fit_norm(reference, features, targets))
    features, targets = collect(decoder, tokenizer, training, teacher.mlp)
    replay_rows = [(ids, [tokenizer.eos_token_id], kwargs, None) for ids, kwargs in replay]
    replay_features, replay_targets = collect_replay(decoder, teacher.mlp, replay_rows)
    feedforward = initialize_from_projections(teacher.mlp, features)
    fit_readout(feedforward, torch.cat((features, replay_features)), torch.cat((targets, replay_targets)),
                None, None, regularization=.08)
    errors = {}
    if feedforward_steps:
        held_x, held_y = collect(decoder, tokenizer, held, teacher.mlp)
        errors['feedforward_initial'] = relative_mse(feedforward, held_x, held_y)
        fit_feedforward(feedforward, (features, targets), (replay_features, replay_targets), feedforward_steps)
        errors['feedforward_fitted'] = relative_mse(feedforward, held_x, held_y)
        print('Held feed-forward errors', errors, flush=True)
    return norms, feedforward.requires_grad_(False).eval(), errors


def align_block(decoder, teacher, block, requests, replay, steps):
    samples = capture(decoder, teacher, requests)
    held, ordinary = samples[:8], samples[8:]
    remembered = capture(decoder, teacher, replay)
    before = local_error(block, held)
    fit(block, ordinary, remembered, steps)
    after = local_error(block, held)
    print('Held block residual error', before, after, flush=True)
    return dict(initial=before, aligned=after)


def main(args):
    fixed = {}
    if args.layer9 is not None:
        fixed[9] = args.layer9
    fixed.update({12: args.layer12, 18: args.layer18})
    if args.layer25 is not None:
        fixed[25] = args.layer25
    if args.layer26 is not None:
        fixed[26] = args.layer26
    if args.layer15 is not None:
        fixed[15] = args.layer15
    if args.layer24 is not None:
        fixed[24] = args.layer24
    if args.layer21 is not None:
        fixed[21] = args.layer21
    if args.layer27 is not None:
        fixed[27] = args.layer27
    paths = (SOURCE, MODEL / 'model.safetensors', MODEL / 'tokenizer.json', MODEL / 'tokenizer_config.json',
             *fixed.values(), *args.compare_candidates,
             *(args.ceval / f'{subject}.parquet' for subject in args.subjects))
    if not args.compare_candidates:
        paths = (*paths, CORPUS, *TRAIN_FILES)
    if args.resume_block is not None:
        paths = (*paths, args.resume_block)
    if args.name_head is not None:
        paths = (*paths, args.name_head, MODEL / 'config.json')
    protected = {path: sha(path) for path in paths}
    provenance = dict(checkpoint_digest=protected[SOURCE], base_digest=protected[MODEL / 'model.safetensors'])
    started = time.perf_counter()
    torch.manual_seed(42117)
    decoder, tokenizer, _, _, organism, _ = load_layer_pair()
    layers = decoder.base.model.layers
    loaded = {}
    for index, path in fixed.items():
        report = read(path.parent / 'result.json')
        declared_backbone = report.get('fixed_layers')
        compatible_backbone = (isinstance(declared_backbone, dict) and bool(declared_backbone)
                               and all(loaded.get(key) == value for key, value in declared_backbone.items()))
        if index in (21, 27) and not compatible_backbone:
            raise ValueError(f'Layer {index} requires its training backbone')
        digest = report['candidate_sha256']
        layers[index] = load_native_block(path, decoder.base, index, candidate_digest=digest, **provenance)
        loaded[str(index)] = digest
    limit = min(layers[index].max_length for index in (6, *fixed))
    questions = list(ceval_questions(args.ceval, tokenizer, args.subjects))
    memory_suites = {'earlier': paired_states(organism, MEMORY),
                     'fresh': paired_states(organism, FRESH_MEMORY, offset=5)}
    if args.resume_block is not None or args.layer27 is not None:
        memory_suites['additional'] = paired_states(organism, ADDITIONAL_MEMORY, offset=3)
    results = {}

    def score(name):
        choices = score_ceval(decoder, questions, limit)
        dialogues = [conversation(decoder, tokenizer, case, limit, decoding=dict(limit=48)) for case in CASES]
        summary = dict(ceval_correct=sum(row['choice'] == row['expected'] for row in choices),
                       ceval_total=sum(row['choice'] is not None for row in choices),
                       dialogue_correct=sum(turn['correct'] for group in dialogues for turn in group),
                       dialogue_eos=sum(turn['eos'] for group in dialogues for turn in group))
        memory = {}
        for suite, (first, shifted) in memory_suites.items():
            earlier = score_memory(decoder, tokenizer, first)
            alternate = score_memory(decoder, tokenizer, shifted)
            memory[suite] = dict(first=earlier, alternate=alternate)
            summary[f'{suite}_read'] = sum(row['correct'] for row in earlier)
            summary[f'{suite}_switches'] = count_switches(earlier, alternate)
        results[name] = dict(summary=summary, ceval=choices, dialogue=dialogues, memory=memory)
        print(name, summary, flush=True)

    score({2: 'three_blocks', 3: 'four_blocks', 4: 'five_blocks', 5: 'six_blocks'}
          .get(len(fixed), f'{len(fixed)}_fixed_blocks'))
    if args.compare_candidates:
        candidates = {}
        fixed_digests = {str(index): protected[path] for index, path in fixed.items()}
        if args.layer == 9:
            # A later fixed backbone can still be used to re-audit a layer-9
            # candidate; the target layer, rather than the newest frozen
            # layer, determines the candidate family here.
            allowed_layers = (9,)
        elif args.layer == 23:
            allowed_layers = (23,)
        elif args.layer27 is not None:
            allowed_layers = SEVENTH_BLOCK_LAYERS
        elif args.layer21 is not None:
            allowed_layers = SIXTH_BLOCK_LAYERS
        else:
            allowed_layers = (9, 21)
        for path in args.compare_candidates:
            report = read(path.parent / 'result.json')
            index = report['layer']
            declared_backbone = report.get('fixed_layers')
            if index not in allowed_layers or index in candidates:
                raise ValueError('Expected distinct replacements trained on the selected backbone')
            if declared_backbone != fixed_digests:
                declared = {} if not isinstance(declared_backbone, dict) else declared_backbone
                mismatches = sorted({*declared, *fixed_digests} - {
                    key for key in set(declared) & set(fixed_digests)
                    if declared[key] == fixed_digests[key]
                })
                raise ValueError(
                    'Candidate fixed-layer provenance mismatch: '
                    + ', '.join(f'{key}={declared.get(key)!r}!={fixed_digests.get(key)!r}'
                                for key in mismatches)
                )
            candidate = load_native_block(path, decoder.base, index, candidate_digest=report['candidate_sha256'],
                                          **provenance)
            if candidate.max_length < limit:
                raise ValueError('Candidate does not cover the baseline position range')
            original = layers[index]
            layers[index] = candidate
            try:
                score(f'layer_{index}')
            finally:
                layers[index] = original
            candidates[index] = protected[path]
            del candidate
        if any(sha(path) != digest for path, digest in protected.items()):
            raise ValueError('A protected input changed')
        write(args.output / 'result.json', dict(results=results, candidates=candidates,
                                                fixed_layers=fixed_digests, subjects=args.subjects,
                                                position_limit=limit, seconds=time.perf_counter() - started,
                                                peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                                                sources={str(path): digest for path, digest in protected.items()}))
        return
    texts = corpus()
    requests = [(tokenizer.encode(text, add_special_tokens=False)[:192], {}) for text in texts]
    replay = replay_requests(organism, tokenizer) + replay_requests(organism, tokenizer, value_offset=2)
    if args.screen_layers:
        errors = {}
        for index in args.screen_layers:
            torch.manual_seed(42117)
            teacher = layers[index]
            norms, feedforward, _ = initialize(decoder, tokenizer, teacher, texts, replay, 0)
            attention = AbsoluteAttention(teacher.self_attn, limit).requires_grad_(False).eval()
            block = assemble(decoder.base, attention, norms, feedforward, index)
            errors[index] = align_block(decoder, teacher, block, requests, replay, args.local_steps)
            layers[index] = block
            try:
                score(f'layer_{index}')
            finally:
                layers[index] = teacher
        if any(sha(path) != digest for path, digest in protected.items()):
            raise ValueError('A protected input changed')
        write(args.output / 'result.json', dict(results=results, local_error=errors, local_steps=args.local_steps,
                                                fixed_layers=loaded, subjects=args.subjects, position_limit=limit,
                                                seconds=time.perf_counter() - started,
                                                peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                                                sources={str(path): digest for path, digest in protected.items()}))
        return
    teacher = layers[args.layer]
    component_errors = {}
    if args.resume_block is None:
        norms, feedforward, component_errors = initialize(decoder, tokenizer, teacher, texts, replay,
                                                          args.feedforward_steps)
        attention = AbsoluteAttention(teacher.self_attn, limit).requires_grad_(False).eval()
    if args.attention_steps:
        source_attention = teacher.self_attn
        attention_rows = capture_attention(decoder, source_attention, requests)
        replay_rows = capture_attention(decoder, source_attention, replay)
        attention.float()
        untrained = attention_error(attention, attention_rows[:8])
        fit_attention(attention, attention_rows[8:], replay_rows, args.attention_steps)
        component_errors.update(attention_initial=untrained,
                                attention_fitted=attention_error(attention, attention_rows[:8]))
        if not args.feedforward_steps:
            held_x, held_y = collect(decoder, tokenizer, texts[:8], teacher.mlp)
            component_errors['feedforward'] = relative_mse(feedforward, held_x, held_y)
        print('Held component errors', component_errors, flush=True)
        teacher.self_attn = attention
        try:
            score('attention_only')
        finally:
            teacher.self_attn = source_attention
    if args.attention_steps or args.feedforward_steps:
        source_mlp = teacher.mlp
        teacher.mlp = feedforward
        try:
            score('feedforward_only')
        finally:
            teacher.mlp = source_mlp
    block_error = None
    if args.resume_block is None:
        block = assemble(decoder.base, attention, norms, feedforward, args.layer)
        block_error = align_block(decoder, teacher, block, requests, replay, args.local_steps)
    else:
        report = read(args.resume_block.parent / 'result.json')
        declared_backbone = report.get('fixed_layers')
        if (not isinstance(declared_backbone, dict)
                or not all(loaded.get(key) == value for key, value in declared_backbone.items())):
            raise ValueError('The starting block requires its training backbone')
        block = load_native_block(args.resume_block, decoder.base, args.layer,
                                  candidate_digest=report['candidate_sha256'], **provenance)
        if block.max_length != limit:
            raise ValueError('Starting block position range differs from the backbone limit')

    examples = dialogue_cases(tokenizer)[::2]
    rollout_stats = None
    if args.student_rollout_tokens:
        layers[args.layer] = block
        continuations = []
        for question, prompt, reference in examples:
            budget = min(args.student_rollout_tokens, len(reference), limit - len(prompt))
            tail = generate(decoder, tokenizer, prompt, budget)
            continuations.append((question, prompt, tail))
        layers[args.layer] = teacher
        rollout_stats = dict(tokens=sum(len(tail) for _, _, tail in continuations),
                             eos=sum(tail[-1] == tokenizer.eos_token_id for _, _, tail in continuations))
        print('Student continuations', rollout_stats, flush=True)
        examples = continuations
    language = cache_language_targets(decoder, examples)
    routing_targets = ()
    name_targets, name_head = (), None
    if args.name_head is not None:
        import deepseek_awake_self_name as names
        from deepseek_awake_recall_intent import matched_rows, rows_for
        from spora.awake_recall_intent import SelfNameIntent

        fingerprint = {path.name: protected[path] for path in (
            SOURCE, MODEL / 'model.safetensors', MODEL / 'config.json', MODEL / 'tokenizer.json',
            MODEL / 'tokenizer_config.json',
        )}
        name_head = SelfNameIntent.load(args.name_head, decoder.base.config.hidden_size, fingerprint).head.to('cuda')
        name_questions = [row['question'] for row in rows_for(names.TRAIN) + matched_rows(names.TRAIN_PAIRS)]
        name_targets = cache_name_targets(decoder, tokenizer, name_questions, name_head)
    if args.routing_weight:
        import deepseek_awake_self_name as names
        import deepseek_awake_subject_switch as subjects
        from deepseek_awake_recall_intent import matched_rows, rows_for

        rows = rows_for(names.TRAIN) + matched_rows(names.TRAIN_PAIRS) + subjects.rows_for(subjects.TRAIN)
        prompts = [encode(tokenizer, [dict(role='user', content=row['question'])]) for row in rows]
        routing_targets = cache_routing_targets(decoder, prompts)
    history_pairs = history_training_pairs(organism, tokenizer) if args.history_replay else ()
    memory = paired_targets(decoder, tokenizer, organism, history_pairs=history_pairs)
    layers[args.layer] = block
    score('local_alignment' if args.resume_block is None else 'starting_candidate')
    losses, trained_parameters = train(decoder, block, language, memory, args.output_steps, contrast_weight=.5,
                                      reference_weight=args.reference_weight,
                                      first_token_weight=args.first_token_weight,
                                      routing_targets=routing_targets, routing_weight=args.routing_weight,
                                      name_targets=name_targets, name_head=name_head, name_weight=args.name_weight,
                                      train_projections=args.train_projections)
    score('output_alignment')

    if any(sha(path) != digest for path, digest in protected.items()):
        raise ValueError('A protected input changed')
    path = args.output / f'layer-{args.layer}.pt'
    metadata = dict(format='spora-qwen-layer-replacement-candidate-v1', layer=args.layer, width=block.width,
                    heads=block.block.heads, max_length=limit, base_weight_sha256=provenance['base_digest'],
                    source_sha256=provenance['checkpoint_digest'])
    atomic_save(dict(metadata=metadata, state={key: value.cpu() for key, value in block.state_dict().items()}), path)
    digest = sha(path)
    layers[args.layer] = load_native_block(path, decoder.base, args.layer, candidate_digest=digest, **provenance)
    score('reloaded')
    if results['reloaded'] != results['output_alignment']:
        raise ValueError('Reloaded block changed evaluation results')
    write(args.output / 'result.json', dict(results=results, candidate_sha256=digest, layer=args.layer,
                                            fixed_layers={index: protected[path] for index, path in fixed.items()},
                                            subjects=args.subjects, position_limit=limit,
                                            local_steps=args.local_steps if args.resume_block is None else 0,
                                            output_steps=args.output_steps, trained_parameters=trained_parameters,
                                            reference_weight=args.reference_weight,
                                            resume_block_sha256=protected.get(args.resume_block),
                                            first_token_weight=args.first_token_weight,
                                            routing_weight=args.routing_weight, routing_examples=len(routing_targets),
                                            name_weight=args.name_weight, name_examples=len(name_targets),
                                            history_replay_pairs=len(history_pairs[0]) if history_pairs else 0,
                                            attention_steps=args.attention_steps, component_errors=component_errors,
                                            feedforward_steps=args.feedforward_steps,
                                            student_rollout_tokens=args.student_rollout_tokens,
                                            train_projections=args.train_projections,
                                            rollout_stats=rollout_stats,
                                            local_error=block_error, losses=losses,
                                            seconds=time.perf_counter() - started,
                                            peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                                            sources={str(path): digest for path, digest in protected.items()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layer9', type=Path, help='Freeze the verified cross-backbone layer-9 candidate')
    parser.add_argument('--layer12', type=Path, required=True)
    parser.add_argument('--layer18', type=Path, required=True)
    parser.add_argument('--layer24', type=Path, help='Freeze the verified native block at layer 24')
    parser.add_argument('--layer21', type=Path, help='Freeze layer 21 when fitting a sixth block')
    parser.add_argument('--layer27', type=Path, help='Freeze layer 27 when fitting a later block')
    parser.add_argument('--layer25', type=Path, help='Freeze the verified native block at layer 25')
    parser.add_argument('--layer26', type=Path, help='Freeze the verified native block at layer 26')
    parser.add_argument('--layer15', type=Path, help='Freeze the verified native block at layer 15')
    parser.add_argument('--layer', type=int, choices=(9, 15, 21, 23, INDEX, 25, 26, 27), default=INDEX)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--compare-candidates', type=Path, nargs='+', default=(),
                        help='Score frozen checkpoints independently against the selected backbone')
    mode.add_argument('--screen-layers', type=int, choices=(15, 25, 26, 27), nargs='+',
                      help='Compare these layers after local alignment without output distillation')
    mode.add_argument('--resume-block', type=Path, help='Continue output alignment from an existing native block')
    parser.add_argument('--ceval', type=Path, required=True)
    parser.add_argument('--subjects', nargs='+', default=SUBJECTS)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--local-steps', type=int, default=64)
    parser.add_argument('--output-steps', type=int, default=96)
    parser.add_argument('--first-token-weight', type=float, default=0.,
                        help='Weight on the memory first-token margin during resumed training')
    parser.add_argument('--history-replay', action='store_true',
                        help='Add paired historical values on training-only addresses')
    parser.add_argument('--routing-weight', type=float, default=0.,
                        help='Match normalized last-layer features on intent training prompts')
    parser.add_argument('--name-head', type=Path, help='Frozen identity intent head to match during layer 25 training')
    parser.add_argument('--name-weight', type=float, default=0.)
    parser.add_argument('--attention-steps', type=int, default=0,
                        help='Fit attention before whole-block alignment and score individual transplants')
    parser.add_argument('--feedforward-steps', type=int, default=0,
                        help='Refine the initialized GELU weights on ordinary and memory activations')
    parser.add_argument('--reference-weight', type=float, default=.25,
                        help='Weight on reference answers in addition to teacher distribution matching')
    parser.add_argument('--student-rollout-tokens', type=int, default=0,
                        help='Collect fixed student continuations up to this many tokens instead of reference answers')
    parser.add_argument('--train-projections', action='store_true',
                        help='Also train QKV and feed-forward input projections during output alignment')
    args = parser.parse_args()
    if min(args.local_steps, args.output_steps) < 1:
        parser.error('Training steps must be positive')
    if args.attention_steps < 0 or args.attention_steps == 1:
        parser.error('Use zero or at least two attention steps')
    if args.feedforward_steps < 0:
        parser.error('Feed-forward steps must be nonnegative')
    if not math.isfinite(args.reference_weight) or args.reference_weight < 0.:
        parser.error('Reference weight must be finite and nonnegative')
    if not math.isfinite(args.first_token_weight) or args.first_token_weight < 0.:
        parser.error('First-token weight must be finite and nonnegative')
    if (args.first_token_weight or args.history_replay) and (
            args.compare_candidates or args.screen_layers or (args.resume_block is None and args.layer27 is None)):
        parser.error('--first-token-weight and --history-replay require resumed or seventh-block training')
    if args.resume_block is not None and (args.layer not in (9, 15, 23, 25, 27) or args.attention_steps or args.feedforward_steps):
        parser.error('--resume-block requires layer 9, 15, 23, 25 or 27 without component pretraining')
    if not math.isfinite(args.routing_weight) or args.routing_weight < 0.:
        parser.error('Routing weight must be finite and nonnegative')
    if args.routing_weight and (args.resume_block is None or args.layer != 25 or args.layer27 is None):
        parser.error('--routing-weight requires resuming layer 25 on the six-block backbone')
    if not math.isfinite(args.name_weight) or args.name_weight < 0.:
        parser.error('Name weight must be finite and nonnegative')
    if bool(args.name_weight) != (args.name_head is not None) or (args.name_head is not None and (
            args.resume_block is None or args.layer != 25 or args.layer27 is None)):
        parser.error('Identity score matching requires --name-head, a positive --name-weight and resumed layer 25')
    if args.student_rollout_tokens < 0 or (args.student_rollout_tokens and args.reference_weight):
        parser.error('Student continuations require a positive token cap and --reference-weight 0')
    if args.layer27 is not None and (args.layer21 is None or args.layer24 is None):
        parser.error('--layer27 requires --layer21 and --layer24')
    if args.layer25 is not None and args.layer not in (9, 15, 23, 26, 27):
        parser.error('--layer25 is only used when fitting layer 9, 15, 23, 26 or 27')
    if args.layer in (9, 15, 26, 27) and args.layer25 is None:
        parser.error(f'Layer {args.layer} requires --layer25')
    if args.layer26 is not None and args.layer not in (9, 15, 23, 27):
        parser.error('--layer26 is only used when fitting layer 9, 15, 23 or 27')
    if args.layer in (9, 15, 27) and args.layer26 is None:
        parser.error(f'Layer {args.layer} requires --layer26')
    if args.layer15 is not None and args.layer not in (9, 23):
        parser.error('--layer15 is only used when fitting layer 9 or 23')
    if args.layer == 9 and args.layer15 is None:
        parser.error('Layer 9 requires --layer15')
    if args.layer == 23 and args.layer9 is None:
        parser.error('Layer 23 requires the verified layer-9 candidate')
    if args.layer9 is not None and args.layer != 23:
        parser.error('--layer9 is only used when fitting layer 23')
    if args.screen_layers:
        screen_layers = (SIXTH_BLOCK_LAYERS + (15,)) if args.layer27 is not None else SIXTH_BLOCK_LAYERS
        if (args.layer21 is None or args.layer24 is None
                or len(set(args.screen_layers)) != len(args.screen_layers)
                or any(index not in screen_layers for index in args.screen_layers)):
            parser.error('--screen-layers requires distinct replacement layers for the selected backbone')
    elif args.compare_candidates:
        if args.layer24 is None:
            parser.error('--compare-candidates requires --layer24')
    else:
        # Layer 9 can be resumed on either the historical four-block backbone
        # or a later backbone that already contains layers 15/21/25/26/27.
        # The old predicate rejected the latter even though all supplied
        # frozen layers are validated by the loader and provenance checks.
        requires_layer24 = args.layer != INDEX
        requires_layer21 = args.layer in (9, 15, 23, 25, 26, 27)
        if (bool(args.layer24) != requires_layer24
                or bool(args.layer21) != requires_layer21):
            parser.error('This target layer requires the matching verified fixed-layer backbone.')
        if (args.layer27 is not None and args.layer not in SEVENTH_BLOCK_LAYERS + (9, 15, 23)
                or args.layer == 26 and args.layer27 is None):
            parser.error('The later-block experiment requires a valid target with --layer27.')
    args.output.mkdir()
    main(args)
