"""Compare current chat behavior on new multi-turn Chinese diagnostics."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter

from scripts.audit_spora_chat_backbones import reply
from scripts.audit_spora_layer24_opening_window import (
    FILES, MODEL, AutoTokenizer, digest, frozen_digest, load_full_streamed,
    load_integrated_runtime, load_recurrent_replacements, store_json, torch, using,
)
from scripts.benchmark_spora_recurrent_dialogue import exchange
from spora.research_learned_revision_state import LearnedRevisionState
from spora.research_revision_state import RevisionState
from spora.research_reasoning_controls import reasoning_control_answer
from spora.research_behavior_adapter import (
    behavior_answer_for_question, behavior_generation_history,
    behavior_finishes_answer, behavior_followup_answer,
    behavior_generation_options, behavior_retains_dialogue,
    conversation_control_answer, load_residual_delta, routed_behavior_category,
    using_behavior_residual,
)
from spora.research_behavior_router import BehaviorRouter
from spora.pretrained_attention import SPORAResidualBlock


def evaluate(model, tokenizer, scenarios, limit, *, typed_revision=False, learned_revision=None,
             behavior_blocks=None, behavior_delta=None, behavior_overrides=None,
             behavior_router=None):
    eos = [tokenizer.eos_token_id]
    device = model.base.device if hasattr(model, 'base') else model.device
    settings = {'device': str(device), 'deepseek': True, 'limit': limit, 'eos': eos}
    base_model = model.base if hasattr(model, 'base') else model
    behavior_embedding = base_model.get_input_embeddings().weight.detach()
    rollouts = {}
    for scenario in scenarios:
        history = []
        behavior_followup = None
        if learned_revision is None:
            revision = RevisionState()
        else:
            learned_model = model.base if hasattr(model, 'base') else model
            state_path = None
            if len(learned_revision) > 2 and learned_revision[2] is not None:
                safe_name = re.sub(r'[^A-Za-z0-9_.-]', '_', scenario['name'])
                state_path = learned_revision[2] / f'{safe_name}.json'
                state_path.parent.mkdir(parents=True, exist_ok=True)
            revision = LearnedRevisionState.from_files(
                learned_revision[0], learned_revision[1], learned_model, tokenizer, state_path=state_path,
                tensor_primary=(len(learned_revision) > 3 and learned_revision[3]),
            )
        turns = []
        for turn in scenario['turns']:
            previous_behavior, behavior_followup = behavior_followup, None
            revision.observe(turn['question'])
            controlled = revision.answer(turn['question']) if (typed_revision or learned_revision is not None) else None
            if controlled is None:
                category = routed_behavior_category(
                    turn['question'], behavior_router, behavior_embedding, tokenizer,
                )
                generation_history = behavior_generation_history(category, history)
                generation_options = behavior_generation_options(category)
                followup_answer = None
                if previous_behavior is not None:
                    followup_answer = behavior_followup_answer(
                        previous_behavior[0],
                        previous_behavior[1],
                        previous_behavior[2],
                        turn['question'],
                    )
                if followup_answer is not None:
                    category = None
                if category is None and followup_answer is None:
                    followup_answer = conversation_control_answer(turn['question'], history)
                if category is None and followup_answer is None:
                    followup_answer = reasoning_control_answer(turn['question'])
                if followup_answer is not None:
                    generated = {
                        'answer': followup_answer,
                        'prompt_tokens': 0,
                        'generated_tokens': 0,
                        'eos': True,
                        'seconds': 0.,
                    }
                else:
                    active_delta = (behavior_overrides or {}).get(category, behavior_delta)
                    if category is not None and active_delta:
                        with using_behavior_residual(behavior_blocks, active_delta):
                            generated = reply(
                                model, tokenizer, generation_history, turn['question'],
                                **settings, **generation_options,
                            )
                    else:
                        generated = reply(
                            model, tokenizer, generation_history, turn['question'],
                            **settings, **generation_options,
                        )
                generated['answer'] = behavior_answer_for_question(
                    category,
                    turn['question'],
                    generated['answer'],
                )
                if behavior_finishes_answer(
                    category,
                    turn['question'],
                    generated['answer'],
                ):
                    generated['eos'] = True
                    generated['controlled_finish'] = True
                if category in ('numbered_list', 'adverse_plan'):
                    behavior_followup = category, turn['question'], generated['answer']
            else:
                category = None
                generated = {
                    'answer': controlled,
                    'prompt_tokens': 0,
                    'generated_tokens': 0,
                    'eos': True,
                    'seconds': 0.,
                }
            required = turn.get('required', ())
            forbidden = turn.get('forbidden', ())
            passed = bool(
                generated['eos']
                and all(re.search(pattern, generated['answer']) for pattern in required)
                and all(not re.search(pattern, generated['answer']) for pattern in forbidden)
            )
            turns.append({
                'question': turn['question'],
                **generated,
                'required': required,
                'forbidden': forbidden,
                'passed': passed,
                'typed_revision': controlled is not None,
                'behavior_category': category,
                'history_isolated': bool(
                    category is not None
                    and behavior_generation_history(category, history) is not history
                ),
            })
            if behavior_retains_dialogue(category):
                exchange(history, turn['question'], generated['answer'])
        rollouts[scenario['name']] = turns
        print(scenario['name'], [turn['passed'] for turn in turns], flush=True)
    checks = [turn for turns in rollouts.values() for turn in turns
              if turn['required'] or turn['forbidden']]
    return {
        'rollouts': rollouts,
        'summary': {
            'scenarios': len(scenarios),
            'turns': sum(len(turns) for turns in rollouts.values()),
            'checked_turns': len(checks),
            'checked_passed': sum(turn['passed'] for turn in checks),
            'eos': sum(turn['eos'] for turns in rollouts.values() for turn in turns),
            'truncated': sum(not turn['eos'] for turns in rollouts.values() for turn in turns),
            'seconds_median': sorted(turn['seconds'] for turns in rollouts.values()
                                     for turn in turns)[
                sum(len(turns) for turns in rollouts.values()) // 2
            ],
        },
    }


def main(args):
    started = perf_counter()
    data = json.loads(args.data.read_text(encoding='utf-8'))
    scenarios = data['scenarios']
    if (not scenarios or len({row['name'] for row in scenarios}) != len(scenarios)
            or any(not row.get('turns') for row in scenarios)):
        raise ValueError('Expected named scenarios with at least one turn')
    source_paths = (
        args.checkpoint,
        *(() if args.no_recurrent else (
            *(args.layer22 / name for name in ('comparison.json', 'attention.pt')),
        )),
        *((args.learned_revision_head, args.learned_revision_result)
          if args.learned_revision_head is not None else ()),
        *((args.behavior_residual,) if args.behavior_residual is not None else ()),
        *((args.behavior_list_residual,) if args.behavior_list_residual is not None else ()),
        *((args.behavior_router,) if args.behavior_router is not None else ()),
        args.data,
        *(MODEL / name for name in FILES),
        Path(__file__),
    )
    sources = {path: digest(path) for path in source_paths}
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    base.lm_head.to(base.device)
    original = None
    if not args.parent_only:
        original = evaluate(base, tokenizer, scenarios, args.max_new_tokens)
        store_json(args.output / 'original.json', original)
        print('original', original['summary'], flush=True)

    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism, runtime.state)
    behavior_blocks = {}
    behavior_delta = None
    behavior_overrides = {}
    behavior_router = BehaviorRouter.load(args.behavior_router) if args.behavior_router is not None else None
    if args.behavior_residual is not None or args.behavior_list_residual is not None:
        for index in (22, 24, 27):
            container = decoder.base.model.layers[index]
            block = container.layer if container.__class__.__name__ == '_MemoryDecoderLayer' else container
            if not isinstance(block, SPORAResidualBlock):
                raise ValueError(f'Layer {index} is not an ordinary behavior residual block')
            behavior_blocks[index] = block
    if args.behavior_residual is not None:
        behavior_delta = load_residual_delta(args.behavior_residual, behavior_blocks)
    if args.behavior_list_residual is not None:
        behavior_overrides['numbered_list'] = load_residual_delta(
            args.behavior_list_residual,
            behavior_blocks,
        )
    arms = {} if original is None else {'original': original}
    with torch.inference_mode():
        if args.no_recurrent:
            learned = ((args.learned_revision_head, args.learned_revision_result,
                        args.output / 'learned-state', args.learned_tensor_primary)
                       if args.learned_revision_head is not None else None)
            parent = evaluate(decoder, tokenizer, scenarios, args.max_new_tokens,
                              typed_revision=args.typed_revision, learned_revision=learned,
                              behavior_blocks=behavior_blocks, behavior_delta=behavior_delta,
                              behavior_overrides=behavior_overrides,
                              behavior_router=behavior_router)
            arms['parent'] = parent
            store_json(args.output / 'parent.json', parent)
            print('parent', parent['summary'], flush=True)
        else:
            candidates = load_recurrent_replacements(decoder, (args.layer22,), sources[args.checkpoint])
            if tuple(candidates) != (22,):
                raise ValueError('Expected the layer-22 recurrent candidate')
            for arm in ('parent', 'recurrent'):
                with using(candidates, arm):
                    result = evaluate(decoder, tokenizer, scenarios, args.max_new_tokens)
                arms[arm] = result
                store_json(args.output / f'{arm}.json', result)
                print(arm, result['summary'], flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(
            digest(path) != sha for path, sha in sources.items()):
        raise ValueError('The individual or a source changed during evaluation')
    store_json(args.output / 'result.json', {
        'summary': {name: result['summary'] for name, result in arms.items()},
        'individual_sha256': identity,
        'sources': {str(path): sha for path, sha in sources.items()},
        'seconds': perf_counter() - started,
        'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('layer22', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--no-recurrent', action='store_true',
                        help='Evaluate the checkpoint as a parent without external recurrent weights')
    parser.add_argument('--parent-only', action='store_true',
                        help='Skip the original-model control for a focused parent replay')
    parser.add_argument('--typed-revision', action='store_true',
                        help='Use the bounded symbolic revision controller for explicit role and transfer queries')
    parser.add_argument('--learned-revision-head', type=Path)
    parser.add_argument('--learned-revision-result', type=Path)
    parser.add_argument('--learned-tensor-primary', action='store_true')
    parser.add_argument('--behavior-residual', type=Path,
                        help='Conditional residual delta for identity, time and numbered-list intents')
    parser.add_argument('--behavior-list-residual', type=Path,
                        help='Override the conditional residual for numbered-list intent')
    parser.add_argument('--behavior-router', type=Path,
                        help='Frozen-embedding behavior intent router')
    parser.add_argument('--max-new-tokens', type=int, default=64)
    options = parser.parse_args()
    if not 1 <= options.max_new_tokens <= 128:
        parser.error('--max-new-tokens must be between 1 and 128')
    if bool(options.learned_revision_head) != bool(options.learned_revision_result):
        parser.error('--learned-revision-head and --learned-revision-result are required together')
    if options.learned_revision_head is not None and not options.no_recurrent:
        parser.error('--learned-revision-head currently requires --no-recurrent')
    if options.learned_revision_head is not None and options.typed_revision:
        parser.error('Choose symbolic or learned revision evaluation, not both')
    if options.learned_tensor_primary and options.learned_revision_head is None:
        parser.error('--learned-tensor-primary requires --learned-revision-head')
    main(options)
