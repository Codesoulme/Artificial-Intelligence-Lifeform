"""Train a low-rank dialogue adapter on one migrated SPORA layer."""

import argparse
import random
import time
from pathlib import Path

import torch.nn as nn
import torch.nn.functional as F

from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from spora.language_training import atomic_save
from train_awake_dialogue_recovery import dialogue_cases, memory_logits
from train_awake_feedforward_replay import paired_targets
from train_awake_multilayer_dialogue import evaluate, load_fixed, install, install_originals
from train_awake_replacement_replay import answer_logits, divergence, load_layer_pair


SEED = 72113


class LowRankLinear(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        if type(rank) is not int or rank < 1:
            raise ValueError('Rank must be a positive integer')
        self.base = base.requires_grad_(False)
        self.down = nn.Parameter(torch.zeros(rank, base.in_features, device=base.weight.device,
                                             dtype=base.weight.dtype))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device,
                                           dtype=base.weight.dtype))
        nn.init.normal_(self.down, std=0.01)
        self.scale = 1.0 / rank

    def forward(self, inputs):
        update = F.linear(F.linear(inputs, self.down), self.up) * self.scale
        return self.base(inputs) + update


def train(decoder, tokenizer, blocks, originals, organism, adapter, rows, steps,
          reference_weight, memory_weight):
    parameters = list(adapter.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=2e-4, weight_decay=0.)
    memory_rows = paired_targets(decoder, tokenizer, organism)
    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    losses = []
    for step in range(steps):
        if step and step % len(order) == 0:
            random.Random(SEED + step).shuffle(order)
        _, prompt, target = rows[order[step % len(order)]]
        install(decoder, blocks)
        student = answer_logits(decoder, prompt, target)
        install_originals(decoder, originals)
        with torch.no_grad():
            teacher = answer_logits(decoder, prompt, target).log_softmax(-1).cpu()
        install(decoder, blocks)
        language_kl = divergence(student, teacher)
        reference = F.cross_entropy(student, torch.tensor(target, device=student.device))
        loss = language_kl + reference_weight * reference
        memory_value = 0.
        if step % 3 == 0:
            memory_prompt, memory_tail, memory_args, memory_teacher = memory_rows[(step // 3) % len(memory_rows)]
            current = memory_logits(decoder, memory_prompt, memory_tail, memory_args)
            memory_loss = divergence(current, memory_teacher)
            loss = loss + memory_weight * memory_loss
            memory_value = memory_loss.item()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(dict(language_kl=language_kl.item(), reference_ce=reference.item(),
                           memory_kl=memory_value))
        if (step + 1) % 24 == 0:
            window = losses[-24:]
            print('Step', step + 1, {key: sum(item[key] for item in window) / len(window)
                                     for key in window[0]}, flush=True)
    install(decoder, blocks)
    return losses


def main(args):
    paths = {index: path for index, path in (
        (9, args.layer9), (12, args.layer12), (15, args.layer15), (18, args.layer18),
        (21, args.layer21), (23, args.layer23), (24, args.layer24), (25, args.layer25),
        (26, args.layer26), (27, args.layer27)) if path is not None}
    protected = {SOURCE: sha(SOURCE), MODEL / 'model.safetensors': sha(MODEL / 'model.safetensors'),
                 MODEL / 'tokenizer.json': sha(MODEL / 'tokenizer.json'),
                 MODEL / 'tokenizer_config.json': sha(MODEL / 'tokenizer_config.json'),
                 **{path: sha(path) for path in paths.values()}}
    started = time.perf_counter()
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    original_layers, blocks = load_fixed(decoder, originals, paths)
    if args.layer not in blocks:
        raise ValueError('Target layer is not among supplied replacement candidates')
    target = blocks[args.layer]
    target.block.out = LowRankLinear(target.block.out, args.rank)
    install(decoder, blocks)
    limit = min(block.max_length for block in blocks.values())
    import audit_awake_multiturn_layers as audit
    questions = list(audit.ceval_questions(args.ceval, tokenizer, args.subjects))
    rows = dialogue_cases(tokenizer)[::2]
    if args.max_language_rows:
        rows = rows[:args.max_language_rows]
    before = evaluate(decoder, tokenizer, organism, questions, limit)
    print('Before', before['summary'], flush=True)
    losses = train(decoder, tokenizer, blocks, original_layers, organism, target.block.out,
                   rows, args.steps, args.reference_weight, args.memory_weight)
    after = evaluate(decoder, tokenizer, organism, questions, limit)
    if any(sha(path) != digest for path, digest in protected.items()):
        raise ValueError('Protected source changed during training')
    adapter_path = args.output / 'adapter.pt'
    atomic_save(dict(format='spora-low-rank-dialogue-adapter-v1', layer=args.layer, rank=args.rank,
                     state={key: value.detach().cpu() for key, value in target.block.out.state_dict().items()
                            if key in ('down', 'up')}), adapter_path)
    write(args.output / 'result.json', dict(format='spora-low-rank-dialogue-diagnostic-v1',
        layer=args.layer, rank=args.rank, steps=args.steps, reference_weight=args.reference_weight,
        memory_weight=args.memory_weight, language_rows=len(rows), before=before, after=after,
        adapter_sha256=sha(adapter_path), losses=losses, seconds=time.perf_counter() - started,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        sources={str(path): digest for path, digest in protected.items()}))
    print('After', after['summary'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('9', '12', '15', '18', '21', '23', '24', '25', '26', '27'):
        parser.add_argument(f'--layer{name}', type=Path, required=name in ('12', '18'))
    parser.add_argument('--layer', type=int, required=True)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--ceval', type=Path, required=True)
    parser.add_argument('--subjects', nargs='+', default=('high_school_chinese', 'logic', 'middle_school_mathematics'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=192)
    parser.add_argument('--max-language-rows', type=int, default=0)
    parser.add_argument('--reference-weight', type=float, default=.5)
    parser.add_argument('--memory-weight', type=float, default=.5)
    args = parser.parse_args()
    if args.layer < 0 or args.rank < 1 or args.steps < 1 or (args.max_language_rows and args.max_language_rows < 1):
        parser.error('Layer, rank, step and row limits must be positive')
    args.output.mkdir()
    main(args)
