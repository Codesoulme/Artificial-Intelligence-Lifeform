"""Diagnose cross-layer dialogue recovery on a frozen SPORA backbone.

The script updates only normalization and output projections in the supplied
replacement layers. The original DeepSeek decoder supplies a language teacher;
memory replay keeps the current value and historical-value behavior observable.
The output is an isolated research artifact and is never installed as the
runtime checkpoint automatically.
"""

import argparse
import random
import time
from pathlib import Path

from audit_awake_multiturn_layers import CASES, ceval_questions, conversation, score_ceval, score_memory
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from spora.language_training import atomic_save
from spora.structure_transfer import load_native_block, SPORALayerReplacement
from train_awake_dialogue_recovery import dialogue_cases, history_cases, memory_logits
from train_awake_feedforward_replay import paired_targets
from train_awake_replacement_replay import answer_logits, divergence, load_layer_pair


SEED = 71423
DEFAULT_LIMIT = 48


def load_fixed(decoder, originals, paths):
    """Load replacement blocks and return their original counterparts."""
    base = decoder.base
    original_layers = {}
    for index, path in paths.items():
        original_layers[index] = originals.get(index, base.model.layers[index])
    loaded = {}
    for index, path in paths.items():
        report = read(path.parent / 'result.json')
        digest = report.get('candidate_sha256')
        if not isinstance(digest, str) or sha(path) != digest:
            raise ValueError(f'Candidate digest mismatch at layer {index}')
        block = load_native_block(path, base, index, candidate_digest=digest,
                                  checkpoint_digest=sha(SOURCE), base_digest=sha(MODEL / 'model.safetensors'))
        loaded[index] = block
        base.model.layers[index] = block
    return original_layers, loaded


def install(decoder, blocks):
    for index, block in blocks.items():
        decoder.base.model.layers[index] = block


def install_originals(decoder, originals):
    for index, block in originals.items():
        decoder.base.model.layers[index] = block


def editable_parameters(blocks):
    groups = []
    for index, block in blocks.items():
        if not isinstance(block, SPORALayerReplacement):
            raise TypeError(f'Layer {index} is not a SPORA replacement')
        modules = (block.block.norm1, block.block.norm2, block.block.out)
        groups.extend(parameter.requires_grad_(True) for module in modules for parameter in module.parameters())
    return groups


@torch.inference_mode()
def evaluate(decoder, tokenizer, organism, questions, position_limit):
    install_originals(decoder, {})
    turns = [conversation(decoder, tokenizer, case, position_limit, decoding=dict(limit=48))
             for case in CASES]
    recalled = score_memory(decoder, tokenizer, history_cases(organism)[1])
    choices = score_ceval(decoder, questions, position_limit)
    summary = dict(
        ceval_correct=sum(row['choice'] == row['expected'] for row in choices),
        ceval_total=sum(row['choice'] is not None for row in choices),
        dialogue_correct=sum(row['correct'] for group in turns for row in group),
        dialogue_eos=sum(row['eos'] for group in turns for row in group),
        memory_correct=sum(row['correct'] for row in recalled),
    )
    return dict(summary=summary, dialogue=turns, memory=recalled, ceval=choices)


def train(decoder, tokenizer, blocks, originals, organism, language_rows, steps,
          reference_weight, memory_weight):
    parameters = editable_parameters(blocks)
    optimizer = torch.optim.AdamW(parameters, lr=2e-5, weight_decay=0.)
    memory_rows = paired_targets(decoder, tokenizer, organism)
    if not language_rows or not memory_rows:
        raise ValueError('Expected language and memory rows')
    rng = random.Random(SEED)
    order = list(range(len(language_rows)))
    rng.shuffle(order)
    losses = []
    for step in range(steps):
        if step and step % len(order) == 0:
            rng.shuffle(order)
        _, prompt, target = language_rows[order[step % len(order)]]
        install(decoder, blocks)
        logits = answer_logits(decoder, prompt, target)
        install_originals(decoder, originals)
        with torch.no_grad():
            teacher = answer_logits(decoder, prompt, target).log_softmax(-1).cpu()
        install(decoder, blocks)
        language_kl = divergence(logits, teacher)
        reference = torch.nn.functional.cross_entropy(logits, torch.tensor(target, device=logits.device))
        loss = language_kl + reference_weight * reference
        memory_kl_value = 0.
        if step % 3 == 0:
            memory_prompt, memory_tail, memory_args, memory_teacher = memory_rows[(step // 3) % len(memory_rows)]
            memory_logits_now = memory_logits(decoder, memory_prompt, memory_tail, memory_args)
            memory_kl = divergence(memory_logits_now, memory_teacher)
            loss = loss + memory_weight * memory_kl
            memory_kl_value = memory_kl.item()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(dict(language_kl=language_kl.item(), reference_ce=reference.item(),
                           memory_kl=memory_kl_value))
        if (step + 1) % 24 == 0:
            window = losses[-24:]
            print('Step', step + 1, {key: sum(row[key] for row in window) / len(window)
                                     for key in window[0]}, flush=True)
    install(decoder, blocks)
    return losses, sum(parameter.numel() for parameter in parameters)


def save_blocks(output, blocks, source_paths):
    saved = {}
    fixed = {str(index): sha(path) for index, path in source_paths.items()}
    base_sha = sha(MODEL / 'model.safetensors')
    source_sha = sha(SOURCE)
    for index, block in blocks.items():
        path = output / f'layer-{index}.pt'
        metadata = dict(format='spora-qwen-layer-replacement-candidate-v1', layer=index,
                        width=block.width, heads=block.block.heads, max_length=block.max_length,
                        base_weight_sha256=base_sha, source_sha256=source_sha)
        atomic_save(dict(metadata=metadata,
                         state={key: value.detach().cpu() for key, value in block.state_dict().items()}), path)
        saved[str(index)] = dict(path=str(path), sha256=sha(path))
    return saved, fixed


def main(args):
    paths = {index: path for index, path in (
        (9, args.layer9), (12, args.layer12), (15, args.layer15), (18, args.layer18),
        (21, args.layer21), (23, args.layer23), (24, args.layer24), (25, args.layer25),
        (26, args.layer26), (27, args.layer27)) if path is not None}
    if len(paths) < 2:
        raise ValueError('Supply at least two replacement candidates')
    protected = {SOURCE: sha(SOURCE), MODEL / 'model.safetensors': sha(MODEL / 'model.safetensors'),
                 MODEL / 'tokenizer.json': sha(MODEL / 'tokenizer.json'),
                 MODEL / 'tokenizer_config.json': sha(MODEL / 'tokenizer_config.json'),
                 **{path: sha(path) for path in paths.values()}}
    started = time.perf_counter()
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    original_layers, blocks = load_fixed(decoder, originals, paths)
    position_limit = min(block.max_length for block in blocks.values())
    questions = list(ceval_questions(args.ceval, tokenizer, args.subjects))
    language_rows = dialogue_cases(tokenizer)[::2]
    if args.max_language_rows:
        language_rows = language_rows[:args.max_language_rows]
    install(decoder, blocks)
    before = evaluate(decoder, tokenizer, organism, questions, position_limit)
    print('Before', before['summary'], flush=True)
    losses, parameter_count = train(decoder, tokenizer, blocks, original_layers, organism,
                                    language_rows, args.steps, args.reference_weight, args.memory_weight)
    after = evaluate(decoder, tokenizer, organism, questions, position_limit)
    install(decoder, blocks)
    if any(sha(path) != digest for path, digest in protected.items()):
        raise ValueError('Protected source changed during training')
    saved, fixed = save_blocks(args.output, blocks, paths)
    write(args.output / 'result.json', dict(
        format='spora-multilayer-dialogue-diagnostic-v1', steps=args.steps,
        reference_weight=args.reference_weight, memory_weight=args.memory_weight,
        trainable_parameter_tensors=parameter_count, language_rows=len(language_rows),
        before=before, after=after, saved=saved, fixed_layers=fixed,
        losses=losses, seconds=time.perf_counter() - started,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        sources={str(path): digest for path, digest in protected.items()},
    ))
    print('After', after['summary'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('9', '12', '15', '18', '21', '23', '24', '25', '26', '27'):
        parser.add_argument(f'--layer{name}', type=Path, required=name in ('12', '18'))
    parser.add_argument('--ceval', type=Path, required=True)
    parser.add_argument('--subjects', nargs='+', default=('high_school_chinese', 'logic', 'middle_school_mathematics'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=192)
    parser.add_argument('--max-language-rows', type=int, default=0)
    parser.add_argument('--reference-weight', type=float, default=.5)
    parser.add_argument('--memory-weight', type=float, default=.5)
    args = parser.parse_args()
    if args.steps < 1 or (args.max_language_rows and args.max_language_rows < 1):
        parser.error('Step and row limits must be positive')
    args.output.mkdir()
    main(args)
