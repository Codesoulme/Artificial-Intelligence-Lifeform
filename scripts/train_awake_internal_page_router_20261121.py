"""Train an opt-in internal current/history page router on frozen SPORA memory."""

import argparse
import random
import time
from pathlib import Path

from audit_awake_feedforward_memory import history_cases
from audit_awake_language_layers import load_layer_pair
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from train_awake_fused_state_reader_20261121 import (
    configure_fused_state,
    training_history_pairs,
)
from train_awake_dialogue_recovery import memory_logits
from spora.language_training import atomic_save
from spora.research_page_router import MemoryPageRouter


SEED = 20261121


def automatic(memory):
    result = dict(memory)
    result.pop('memory_slots', None)
    return result


def train(router, decoder, rows, steps, learning_rate):
    optimizer = torch.optim.AdamW(router.parameters(), lr=learning_rate, weight_decay=0.)
    rng = random.Random(SEED)
    losses = []
    for step in range(steps):
        prompt, controls, target = rows[rng.randrange(len(rows))]
        optimizer.zero_grad(set_to_none=True)
        route_memory = automatic(controls)
        prompt_inputs = torch.tensor([prompt], device='cuda')
        decoder(input_ids=prompt_inputs, logits_to_keep=1, **route_memory)
        route_logits = router.last_logits
        if route_logits is None:
            raise ValueError('Page router did not receive prompt features')
        slot = int(controls['memory_slots'].reshape(-1)[0])
        route_loss = torch.nn.functional.cross_entropy(
            route_logits, torch.tensor([slot], device=route_logits.device))
        logits = memory_logits(decoder, prompt, target, route_memory)
        answer_loss = torch.nn.functional.cross_entropy(logits, torch.tensor(target, device=logits.device))
        loss = route_loss + .25 * answer_loss
        if not bool(torch.isfinite(loss)):
            raise ValueError('Nonfinite page-router loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(router.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 32 == 0 or step + 1 == steps:
            print('Step', step + 1, 'loss', sum(losses[-32:]) / min(32, len(losses)), flush=True)
    return losses


@torch.inference_mode()
def evaluate(decoder, tokenizer, organism, rows, score):
    results = []
    for question, expected, controls, _ in rows:
        result = score(decoder, tokenizer, question, expected, automatic(controls), 8)
        results.append(result)
    return results


def summary(rows):
    return {
        'rows': len(rows),
        'exact_tokens': sum(row['exact_tokens'] for row in rows),
        'contains_expected': sum(row['contains_expected'] for row in rows),
        'first_token_rank_1': sum(row['first_token_rank'] == 1 for row in rows),
        'natural_end': sum(row['eos'] for row in rows),
        'mean_first_token_rank': sum(row['first_token_rank'] for row in rows) / len(rows),
    }


def main(output: Path, reader: Path, steps: int, learning_rate: float):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    started = time.perf_counter()
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    reader_report = read(reader.parent / 'result.json')
    if reader_report.get('reader_sha256') != sha(reader):
        raise ValueError('Reader digest does not match its report')
    configure_fused_state(decoder, originals, reader_report['fraction'])
    payload = torch.load(reader, map_location='cpu', weights_only=True)
    decoder.reader.load_state_dict(payload['state'], strict=True)
    decoder.eval().requires_grad_(False)

    router = MemoryPageRouter(decoder.base.config.hidden_size, max_pages=2).to('cuda')
    decoder.attach_page_router(router)
    router.train()
    rows = []
    for pair in training_history_pairs(organism, tokenizer):
        rows.extend((prompt, controls,
                     tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id])
                    for prompt, controls, answer in pair)
    if not rows:
        raise ValueError('No page-router training rows')

    from audit_awake_automatic_history_routing_20261121 import score

    router.eval()
    _, held = history_cases(organism)
    before_rows = evaluate(decoder, tokenizer, organism, held, score)
    router.train()
    losses = train(router, decoder, rows, steps, learning_rate)
    router.eval()
    after_rows = evaluate(decoder, tokenizer, organism, held, score)
    router.validate()
    output.mkdir(parents=True, exist_ok=True)
    router_path = output / 'router.pt'
    atomic_save({
        'format': MemoryPageRouter.format,
        'config': router.config_dict(),
        'source_sha256': sha(SOURCE),
        'base_sha256': sha(MODEL / 'model.safetensors'),
        'reader_sha256': sha(reader),
        'state': {name: value.detach().cpu() for name, value in router.state_dict().items()},
    }, router_path)
    if sha(reader) != reader_report['reader_sha256']:
        raise ValueError('Reader changed during router training')
    write(output / 'result.json', {
        'format': 'spora-internal-page-router-diagnostic-v1',
        'router_sha256': sha(router_path),
        'source_sha256': sha(SOURCE),
        'base_sha256': sha(MODEL / 'model.safetensors'),
        'reader_sha256': sha(reader),
        'config': router.config_dict(),
        'steps': steps,
        'learning_rate': learning_rate,
        'training_rows': len(rows),
        'before': summary(before_rows),
        'after': summary(after_rows),
        'losses': losses,
        'before_rows': before_rows,
        'after_rows': after_rows,
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
        'limitations': [
            'Two-page bounded experiment with caller-supplied entity addresses.',
            'The router selects a page; it does not infer identity or read permission.',
            'Training and evaluation use a small authored memory set.',
            'No formal deployment checkpoint is modified.',
        ],
    })
    print({'before': summary(before_rows), 'after': summary(after_rows)}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reader', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=0.003)
    args = parser.parse_args()
    if args.steps < 1 or args.learning_rate <= 0:
        parser.error('Expected positive steps and learning rate')
    main(args.output, args.reader, args.steps, args.learning_rate)
