"""Train a zero-initialized cross-layer state bridge on paired memory reads."""

import argparse
import random
import time
from pathlib import Path

from audit_awake_feedforward_memory import HISTORY, history_cases
from audit_awake_language_layers import load_layer_pair
from audit_awake_multiturn_layers import CEVAL_SUBJECTS, ceval_questions
from audit_awake_original_all_control_20261121 import evaluate
from deepseek_output_aligned_memory import MODEL, ROOT, SOURCE, sha, torch, write
from scripts.deepseek_spora_memory_answer_distill import _memory_args
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.internal_memory import observe_sourced
from spora.language_training import atomic_save
from spora.research_cross_layer_state import CrossLayerStateBridge
from train_awake_dialogue_recovery import memory_logits
from train_awake_fused_state_reader_20261121 import build_alternate_history, training_history_pairs
from train_awake_feedforward_replay import paired_targets
from train_awake_replacement_replay import answer_logits, divergence, switch


SEED = 20261121
LAYERS = (5, 17)
TRAIN_HISTORY = (
    ((5, '小雨', 0, 1), (10, '阿哲', 2, 3), (16, '小梅', 4, 5), (27, '阿远', 6, 7)),
    ((5, '小雨', 2, 3), (10, '阿哲', 4, 5), (16, '小梅', 6, 7), (27, '阿远', 0, 1)),
)


def configure(decoder, originals, rank):
    switch(decoder, originals)
    decoder.migrate_pretrained_blocks()
    for index in decoder.layer_indices:
        decoder.use_feedforward_memory(index, fraction=0.)
    bridge = CrossLayerStateBridge(decoder.base.config.hidden_size, rank=rank).to('cuda')
    decoder.attach_cross_layer_bridge(bridge)
    return bridge


def freeze_for_bridge(decoder, bridge):
    decoder.requires_grad_(False)
    bridge.requires_grad_(True)
    parameters = list(bridge.parameters())
    if not parameters:
        raise ValueError('Cross-layer bridge has no trainable parameters')
    return parameters


def train_bridge(decoder, bridge, rows, steps, learning_rate, cross_entropy_weight, contrast_weight):
    parameters = freeze_for_bridge(decoder, bridge)
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.)
    rng = random.Random(SEED)
    pair_width = len(rows) // 2
    if not pair_width or len(rows) % 2:
        raise ValueError('Expected paired memory rows')
    losses = []
    for step in range(steps):
        row_index = rng.randrange(len(rows))
        prompt, target, controls, teacher = rows[row_index]
        logits = memory_logits(decoder, prompt, target, controls)
        teacher_loss = divergence(logits, teacher.to(logits.device))
        value_loss = torch.nn.functional.cross_entropy(
            logits, torch.tensor(target, device=logits.device))
        loss = teacher_loss + cross_entropy_weight * value_loss
        contrast = logits.new_zeros(())
        pair_index = row_index % pair_width
        paired = rows[pair_index + pair_width]
        if paired[0] != prompt:
            raise ValueError('Memory pair prompts are not aligned')
        position = next((i for i, (left, right) in enumerate(zip(target, paired[1]))
                         if left != right), None)
        if position is not None:
            contrast = torch.nn.functional.softplus(
                1. - (logits[position, target[position]] - logits[position, paired[1][position]]))
            loss = loss + contrast_weight * contrast
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append({'teacher_kl': float(teacher_loss.detach()),
                       'value_ce': float(value_loss.detach()),
                       'contrast': float(contrast.detach())})
        if (step + 1) % 32 == 0 or step + 1 == steps:
            window = losses[-32:]
            print('Step', step + 1, {
                key: round(sum(row[key] for row in window) / len(window), 6)
                for key in window[0]}, flush=True)
    bridge.requires_grad_(False).eval()
    return losses


def main(output, ceval, steps, learning_rate, cross_entropy_weight, contrast_weight, rank):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    subjects = tuple(CEVAL_SUBJECTS)
    script = Path(__file__).resolve()
    sources = (SOURCE, MODEL / 'model.safetensors', MODEL / 'tokenizer.json',
               MODEL / 'tokenizer_config.json', ROOT / 'data/chinese-foundations.json',
               script, Path(CrossLayerStateBridge.__module__.replace('.', '/') + '.py'),
               *(ceval / f'{subject}.parquet' for subject in subjects))
    sources = tuple(path if path.is_absolute() else ROOT / path for path in sources)
    protected = {path: sha(path) for path in sources}
    started = time.perf_counter()
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    bridge = configure(decoder, originals, rank)
    if tuple(decoder.layer_indices) != LAYERS:
        raise ValueError(f'Unexpected memory layers: {decoder.layer_indices}')
    questions = list(ceval_questions(ceval, tokenizer))
    _, held_memory = history_cases(organism)
    _, alternate_memory = history_cases(organism, build_alternate_history(organism))
    baseline = evaluate(decoder, tokenizer, organism, ceval,
                        decoder.base.config.max_position_embeddings)
    rows = paired_targets(decoder, tokenizer, organism,
                          history_pairs=training_history_pairs(organism, tokenizer))
    if not rows:
        raise ValueError('Expected paired memory rows')
    print('Baseline', baseline['summary'], flush=True)
    losses = train_bridge(decoder, bridge, rows, steps, learning_rate,
                          cross_entropy_weight, contrast_weight)
    trained = evaluate(decoder, tokenizer, organism, ceval,
                       decoder.base.config.max_position_embeddings)
    output.mkdir(parents=True, exist_ok=True)
    bridge_path = output / 'bridge.pt'
    atomic_save({'format': CrossLayerStateBridge.format, 'config': bridge.config_dict(),
                 'layers': list(decoder.layer_indices), 'source_sha256': protected[SOURCE],
                 'base_sha256': protected[MODEL / 'model.safetensors'],
                 'state': {name: value.detach().cpu() for name, value in bridge.state_dict().items()}},
                bridge_path)
    if any(sha(path) != digest for path, digest in protected.items()):
        raise ValueError('A protected source changed during training')
    write(output / 'result.json', {
        'format': 'spora-cross-layer-state-bridge-diagnostic-v1',
        'config': bridge.config_dict(), 'layers': list(decoder.layer_indices),
        'steps': steps, 'learning_rate': learning_rate,
        'cross_entropy_weight': cross_entropy_weight,
        'contrast_weight': contrast_weight, 'memory_sequences': len(rows),
        'baseline': baseline, 'trained': trained, 'losses': losses,
        'bridge_sha256': sha(bridge_path),
        'sources': {str(path): digest for path, digest in protected.items()},
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
    })
    print('Trained', trained['summary'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ceval', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--cross-entropy-weight', type=float, default=.25)
    parser.add_argument('--contrast-weight', type=float, default=.5)
    parser.add_argument('--rank', type=int, default=32)
    args = parser.parse_args()
    if (not args.ceval.is_dir() or args.steps < 1 or args.learning_rate <= 0
            or args.cross_entropy_weight < 0 or args.contrast_weight < 0 or args.rank < 1):
        parser.error('Expected valid positive steps/rate/rank and nonnegative weights')
    main(args.output, args.ceval, args.steps, args.learning_rate,
         args.cross_entropy_weight, args.contrast_weight, args.rank)
