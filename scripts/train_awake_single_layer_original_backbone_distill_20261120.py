"""Distill one SPORA layer while every other language layer stays original."""

import argparse
import copy
import random
import time
from pathlib import Path

from audit_awake_feedforward_memory import HISTORY, history_cases
from audit_awake_multiturn_layers import CEVAL_SUBJECTS, ceval_questions
from audit_awake_native_block import evaluate_with_value_switches
from deepseek_output_aligned_memory import MODEL, ROOT, SOURCE, read, sha, torch, write
from spora.language_training import atomic_save
from spora.structure_transfer import load_native_block
from train_awake_dialogue_recovery import dialogue_cases, memory_logits
from train_awake_feedforward_replay import paired_targets
from train_awake_partial_layer import corpus
from train_awake_replacement_replay import answer_logits, divergence, load_layer_pair, switch


SEED = 20261120


def plain_cases(tokenizer):
    """Create short continuation targets from inspectable Chinese source rows."""
    rows = []
    for text in corpus():
        tokens = tokenizer.encode(text, add_special_tokens=False)[:192]
        if len(tokens) < 10:
            continue
        split = max(4, min(len(tokens) - 2, len(tokens) // 2))
        tail = tokens[split:min(len(tokens), split + 48)]
        if len(tail) >= 2:
            rows.append((tokens[:split], tail))
    return rows


@torch.no_grad()
def cache_targets(decoder, tokenizer, dialogues, prose, memory):
    language = []
    for _, prompt, target in dialogues:
        target_logits = answer_logits(decoder, prompt, target).log_softmax(-1).cpu()
        language.append((prompt, target, target_logits, 'dialogue'))
    for prompt, target in prose:
        target_logits = answer_logits(decoder, prompt, target).log_softmax(-1).cpu()
        language.append((prompt, target, target_logits, 'prose'))
    memory_rows = []
    for prompt, target, controls, _ in memory:
        target_logits = memory_logits(decoder, prompt, target, controls).log_softmax(-1).cpu()
        memory_rows.append((prompt, target, controls, target_logits))
    return language, memory_rows


def train(decoder, candidate, language, memory, steps, learning_rate, nll_weight):
    candidate.requires_grad_(True).train()
    parameters = list(candidate.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.)
    rng = random.Random(SEED)
    losses = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        if memory and step % 4 == 0:
            prompt, target, controls, teacher = memory[step // 4 % len(memory)]
            logits = memory_logits(decoder, prompt, target, controls)
            source = 'memory'
        else:
            prompt, target, teacher, source = language[rng.randrange(len(language))]
            logits = answer_logits(decoder, prompt, target)
        kl = divergence(logits, teacher)
        nll = torch.nn.functional.cross_entropy(logits, torch.tensor(target, device=logits.device))
        loss = kl + nll_weight * nll
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(dict(source=source, kl=float(kl.detach()), nll=float(nll.detach()),
                           total=float(loss.detach())))
        if (step + 1) % 32 == 0:
            window = losses[-32:]
            print('Step', step + 1, {name: round(sum(row[name] for row in window) / len(window), 5)
                                     for name in ('kl', 'nll', 'total')}, flush=True)
    candidate.requires_grad_(False).eval()
    return losses


def main(output, ceval, layer_index, steps, learning_rate, nll_weight):
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    sources = (SOURCE, MODEL / 'model.safetensors', MODEL / 'tokenizer.json',
               MODEL / 'tokenizer_config.json', ROOT / 'data/chinese-foundations.json',
               ROOT / 'data/chinese-pilot/source.json', script,
               *(ceval / f'{subject}.parquet' for subject in CEVAL_SUBJECTS))
    protected = {path: sha(path) for path in sources}
    started = time.perf_counter()
    decoder, tokenizer, originals, replacements, organism, _ = load_layer_pair()
    if layer_index not in replacements:
        raise ValueError(f'Layer {layer_index} is not an active replacement')
    base = decoder.base
    original_layers = dict(originals)
    candidate = copy.deepcopy(replacements[layer_index]).requires_grad_(False).eval()
    position_limit = min(candidate.max_length, base.config.max_position_embeddings)
    questions = list(ceval_questions(ceval, tokenizer))
    _, held_memory = history_cases(organism)
    changed = [(key, name, (earlier + 2) % 8, (current + 2) % 8)
               for key, name, earlier, current in HISTORY]
    _, alternate_memory = history_cases(organism, changed)

    switch(decoder, original_layers)
    dialogues = dialogue_cases(tokenizer)
    prose = plain_cases(tokenizer)
    replay = paired_targets(decoder, tokenizer, organism)
    language, memory = cache_targets(decoder, tokenizer, dialogues, prose, replay)
    if not language or not memory:
        raise ValueError('The distillation curriculum is empty')

    variants = {'original_backbone': original_layers,
                'single_layer_candidate': {**original_layers, layer_index: candidate}}
    results = {}
    for name, layers in variants.items():
        switch(decoder, layers)
        results[name] = evaluate_with_value_switches(
            decoder, tokenizer, held_memory, alternate_memory, questions, position_limit)
        print(name, results[name]['summary'], flush=True)

    switch(decoder, {**original_layers, layer_index: candidate})
    losses = train(decoder, candidate, language, memory, steps, learning_rate, nll_weight)
    results['trained_candidate'] = evaluate_with_value_switches(
        decoder, tokenizer, held_memory, alternate_memory, questions, position_limit)
    print('trained_candidate', results['trained_candidate']['summary'], flush=True)

    base_digest = protected[MODEL / 'model.safetensors']
    source_digest = protected[SOURCE]
    candidate_path = output / f'layer-{layer_index}.pt'
    metadata = dict(format='spora-qwen-layer-replacement-candidate-v1', layer=layer_index,
                    width=candidate.width, heads=candidate.block.heads, max_length=candidate.max_length,
                    base_weight_sha256=base_digest, source_sha256=source_digest)
    atomic_save(dict(metadata=metadata,
                     state={name: value.detach().cpu() for name, value in candidate.state_dict().items()}),
                candidate_path)
    candidate_digest = sha(candidate_path)
    reloaded = load_native_block(candidate_path, base, layer_index,
                                 checkpoint_digest=source_digest, base_digest=base_digest,
                                 candidate_digest=candidate_digest)
    switch(decoder, {**original_layers, layer_index: reloaded})
    results['reloaded_candidate'] = evaluate_with_value_switches(
        decoder, tokenizer, held_memory, alternate_memory, questions, position_limit)
    print('reloaded_candidate', results['reloaded_candidate']['summary'], flush=True)
    if results['trained_candidate'] != results['reloaded_candidate']:
        raise ValueError('Reloaded candidate changed the evaluation result')
    if any(sha(path) != digest for path, digest in protected.items()):
        raise ValueError('A protected source changed during distillation')
    write(output / 'result.json', {
        'format': 'spora-single-layer-original-backbone-distillation-v1',
        'layer': layer_index,
        'steps': steps,
        'learning_rate': learning_rate,
        'nll_weight': nll_weight,
        'position_limit': position_limit,
        'candidate_sha256': candidate_digest,
        'dialogue_sequences': len(dialogues),
        'prose_sequences': len(prose),
        'memory_sequences': len(memory),
        'language_tokens': sum(len(row[1]) for row in language),
        'memory_tokens': sum(len(row[1]) for row in memory),
        'losses': losses,
        'results': results,
        'sources': {str(path): digest for path, digest in protected.items()},
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ceval', type=Path, required=True)
    parser.add_argument('--layer', type=int, default=12)
    parser.add_argument('--steps', type=int, default=192)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--nll-weight', type=float, default=.25)
    args = parser.parse_args()
    if args.steps < 1 or args.learning_rate <= 0 or args.nll_weight < 0:
        parser.error('Steps and learning rate must be positive; NLL weight must be nonnegative')
    if not args.ceval.is_dir():
        parser.error('C-Eval directory does not exist')
    main(args.output, args.ceval, args.layer, args.steps, args.learning_rate, args.nll_weight)
