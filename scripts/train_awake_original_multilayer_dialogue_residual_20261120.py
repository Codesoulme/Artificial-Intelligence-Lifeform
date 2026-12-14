"""Train zero initialized residuals on an original DeepSeek language backbone."""

import argparse
import random
import time
from pathlib import Path

from audit_awake_feedforward_memory import HISTORY, history_cases
from audit_awake_multiturn_layers import CEVAL_SUBJECTS, ceval_questions
from audit_awake_native_block import evaluate_with_value_switches
from deepseek_output_aligned_memory import MODEL, ROOT, SOURCE, read, sha, torch, write
from spora.language_training import atomic_save
from spora.research_lowrank_residual import ZeroInitLowRankLinear
from train_awake_dialogue_recovery import dialogue_cases, memory_logits
from train_awake_feedforward_replay import paired_targets
from train_awake_partial_layer import corpus
from train_awake_replacement_replay import answer_logits, divergence, load_layer_pair, switch


LAYERS = (9, 15, 21, 27)
SEED = 20261120


def prose_cases(tokenizer):
    rows = []
    for text in corpus():
        tokens = tokenizer.encode(text, add_special_tokens=False)[:192]
        if len(tokens) < 10:
            continue
        split = max(4, min(len(tokens) - 2, len(tokens) // 2))
        target = tokens[split:min(len(tokens), split + 48)]
        if len(target) >= 2:
            rows.append((tokens[:split], target))
    return rows


@torch.no_grad()
def cache_language(decoder, tokenizer, dialogues, prose):
    rows = []
    for _, prompt, target in dialogues:
        rows.append((prompt, target, answer_logits(decoder, prompt, target).log_softmax(-1).cpu(), 'dialogue'))
    for prompt, target in prose:
        rows.append((prompt, target, answer_logits(decoder, prompt, target).log_softmax(-1).cpu(), 'prose'))
    return rows


def attach_adapters(decoder):
    adapters = {}
    for index in LAYERS:
        layer = decoder.base.model.layers[index]
        if hasattr(layer.self_attn.o_proj, 'base') or hasattr(layer.mlp.down_proj, 'base'):
            raise ValueError(f'Layer {index} already contains a residual adapter')
        attention = ZeroInitLowRankLinear(layer.self_attn.o_proj, 8, parameter_dtype=torch.float32)
        feedforward = ZeroInitLowRankLinear(layer.mlp.down_proj, 8, parameter_dtype=torch.float32)
        layer.self_attn.o_proj = attention
        layer.mlp.down_proj = feedforward
        adapters[index] = {'attention_output': attention, 'feedforward_output': feedforward}
    return adapters


def train(decoder, adapters, language, memory, steps, learning_rate):
    parameters = [parameter for group in adapters.values() for module in group.values()
                  for parameter in (module.down, module.up)]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.)
    rng = random.Random(SEED)
    losses = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        if memory and step % 4 == 0:
            prompt, target, controls, teacher = memory[(step // 4) % len(memory)]
            logits = memory_logits(decoder, prompt, target, controls)
            kl = divergence(logits, teacher)
            nll = torch.nn.functional.cross_entropy(logits, torch.tensor(target, device=logits.device))
            loss = kl + .25 * nll
            source = 'memory'
        else:
            prompt, target, teacher, source = language[rng.randrange(len(language))]
            logits = answer_logits(decoder, prompt, target)
            kl = divergence(logits, teacher)
            nll = torch.nn.functional.cross_entropy(logits, torch.tensor(target, device=logits.device))
            loss = kl + (.25 if source == 'dialogue' else .05) * nll
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(dict(source=source, kl=float(kl.detach()), nll=float(nll.detach()),
                           total=float(loss.detach())))
        if (step + 1) % 32 == 0:
            window = losses[-32:]
            print('Step', step + 1, {name: round(sum(row[name] for row in window) / len(window), 5)
                                     for name in ('kl', 'nll', 'total')}, flush=True)
    for group in adapters.values():
        for module in group.values():
            module.requires_grad_(False).eval()
    return losses


def main(output, ceval, steps, learning_rate):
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
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    switch(decoder, originals)
    questions = list(ceval_questions(ceval, tokenizer))
    _, held_memory = history_cases(organism)
    changed = [(key, name, (earlier + 2) % 8, (current + 2) % 8)
               for key, name, earlier, current in HISTORY]
    _, alternate_memory = history_cases(organism, changed)
    dialogues = dialogue_cases(tokenizer)
    prose = prose_cases(tokenizer)
    replay = paired_targets(decoder, tokenizer, organism)
    language = cache_language(decoder, tokenizer, dialogues, prose)
    if not language or not replay:
        raise ValueError('The dialogue or memory curriculum is empty')
    limit = decoder.base.config.max_position_embeddings

    results = {}
    results['original'] = evaluate_with_value_switches(
        decoder, tokenizer, held_memory, alternate_memory, questions, limit)
    print('original', results['original']['summary'], flush=True)
    adapters = attach_adapters(decoder)
    results['zero_initialized'] = evaluate_with_value_switches(
        decoder, tokenizer, held_memory, alternate_memory, questions, limit)
    print('zero_initialized', results['zero_initialized']['summary'], flush=True)
    if results['zero_initialized'] != results['original']:
        raise ValueError('Zero initialized adapters changed the original behavior')
    losses = train(decoder, adapters, language, replay, steps, learning_rate)
    results['trained'] = evaluate_with_value_switches(
        decoder, tokenizer, held_memory, alternate_memory, questions, limit)
    print('trained', results['trained']['summary'], flush=True)

    adapter_hashes = {}
    for index, group in adapters.items():
        path = output / f'layer-{index}-residuals.pt'
        atomic_save({
            'format': 'spora-original-multilayer-dialogue-residual-v1',
            'layer': index,
            'rank': 8,
            'source_sha256': protected[SOURCE],
            'base_sha256': protected[MODEL / 'model.safetensors'],
            'state': {name: {'down': module.down.detach().cpu(), 'up': module.up.detach().cpu()}
                      for name, module in group.items()},
        }, path)
        adapter_hashes[str(index)] = sha(path)
    if any(sha(path) != digest for path, digest in protected.items()):
        raise ValueError('A protected source changed during training')
    write(output / 'result.json', {
        'format': 'spora-original-multilayer-dialogue-residual-diagnostic-v1',
        'layers': LAYERS,
        'rank': 8,
        'steps': steps,
        'learning_rate': learning_rate,
        'dialogue_sequences': len(dialogues),
        'prose_sequences': len(prose),
        'memory_sequences': len(replay),
        'language_tokens': sum(len(row[1]) for row in language),
        'losses': losses,
        'results': results,
        'adapter_sha256': adapter_hashes,
        'sources': {str(path): digest for path, digest in protected.items()},
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ceval', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    args = parser.parse_args()
    if args.steps < 1 or args.learning_rate <= 0 or not args.ceval.is_dir():
        parser.error('Expected positive steps, learning rate, and an existing C-Eval directory')
    main(args.output, args.ceval, args.steps, args.learning_rate)
