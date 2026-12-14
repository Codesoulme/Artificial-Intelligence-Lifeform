"""Train only the SPORA state reader on a function-preserving fused backbone."""

import argparse
import random
import time
from pathlib import Path

from audit_awake_feedforward_memory import HISTORY, history_cases
from audit_awake_language_layers import load_layer_pair
from audit_awake_multiturn_layers import CEVAL_SUBJECTS, ceval_questions
from audit_awake_original_all_control_20261121 import evaluate
from deepseek_output_aligned_memory import MODEL, ROOT, SOURCE, read, sha, torch, write
from scripts.deepseek_semantic_value_pilot import WORDS
from scripts.deepseek_spora_memory_answer_distill import _memory_args
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.language_training import atomic_save
from spora.internal_memory import observe_sourced
from train_awake_dialogue_recovery import dialogue_cases, memory_logits
from train_awake_feedforward_replay import paired_targets
from train_awake_replacement_replay import answer_logits, divergence, switch


SEED = 20261121
FRACTION = 0.05
TRAIN_HISTORY = (
    ((5, '小雨', 0, 1), (10, '阿哲', 2, 3), (16, '小梅', 4, 5), (27, '阿远', 6, 7)),
    ((5, '小雨', 2, 3), (10, '阿哲', 4, 5), (16, '小梅', 6, 7), (27, '阿远', 0, 1)),
)


@torch.no_grad()
def cache_language_targets(decoder, examples):
    return [
        (prompt, target, answer_logits(decoder, prompt, target).log_softmax(-1).cpu())
        for _, prompt, target in examples
    ]


def configure_fused_state(decoder, originals, fraction):
    switch(decoder, originals)
    decoder.migrate_pretrained_blocks()
    for index in decoder.layer_indices:
        decoder.use_feedforward_memory(index, fraction=fraction)


def editable_reader(reader):
    if not hasattr(reader, 'native_sites') or len(reader.native_sites) != 2:
        raise ValueError('Expected the native SPORA reader with two sites')
    parameters = []
    for site in reader.native_sites:
        for module in (site.read_out, site.read_gate):
            parameters.extend(module.parameters())
    for parameter in reader.parameters():
        parameter.requires_grad_(False)
    for parameter in parameters:
        parameter.requires_grad_(True)
    return parameters


def build_alternate_history(organism):
    return tuple((key, name, (earlier + 2) % 8, (current + 2) % 8)
                 for key, name, earlier, current in HISTORY)


def training_history_pairs(organism, tokenizer):
    pairs = []
    for plan in TRAIN_HISTORY:
        state = fresh_controlled_state(organism)
        for key, _, earlier, current in plan:
            for value in (earlier, current):
                state, decision = observe_sourced(organism, state, key, value, 'direct', 1.)
                if not decision['current_write']:
                    raise ValueError('Controlled training history write rejected')
        rows = []
        for index, (key, name, earlier, current) in enumerate(plan):
            for intent, expected in (('current', current), ('past', earlier)):
                question = (f'{name}现在最喜欢喝什么饮料？' if intent == 'current'
                            else f'{name}最早那次偏爱喝什么？')
                rendered = tokenizer.apply_chat_template(
                    [dict(role='user', content=question)], tokenize=False,
                    add_generation_prompt=True) + '</think>\n\n'
                prompt = tokenizer.encode(rendered, add_special_tokens=False)
                controls = _memory_args(organism, state, {
                    'key': key, 'intent': intent, 'event_time': 2 * index,
                })
                rows.append((prompt, controls, WORDS[expected]))
        pairs.append(rows)
    return tuple(pairs)


def train_reader(decoder, memory, language, steps, learning_rate, cross_entropy_weight,
                 contrast_weight):
    parameters = editable_reader(decoder.reader)
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.)
    rng = random.Random(SEED)
    losses = []
    pair_width = len(memory) // 2
    if not pair_width or len(memory) % 2:
        raise ValueError('Expected paired memory rows')
    for step in range(steps):
        row_index = rng.randrange(len(memory))
        prompt, target, controls, teacher = memory[row_index]
        logits = memory_logits(decoder, prompt, target, controls)
        teacher_loss = divergence(logits, teacher.to(logits.device))
        value_loss = torch.nn.functional.cross_entropy(
            logits, torch.tensor(target, device=logits.device))
        loss = teacher_loss + cross_entropy_weight * value_loss
        contrast_value = logits.new_zeros(())
        pair_index = row_index % pair_width
        paired_row = memory[pair_index + pair_width]
        if paired_row[0] != prompt:
            raise ValueError('Memory pair prompts are not aligned')
        position = next((i for i, (left, right) in enumerate(zip(target, paired_row[1]))
                         if left != right), None)
        if position is not None:
            contrast_value = torch.nn.functional.softplus(
                1. - (logits[position, target[position]]
                      - logits[position, paired_row[1][position]]))
            loss = loss + contrast_weight * contrast_value
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(dict(teacher_kl=float(teacher_loss.detach()),
                           value_ce=float(value_loss.detach()),
                           contrast=float(contrast_value.detach())))
        if (step + 1) % 32 == 0 or step + 1 == steps:
            window = losses[-32:]
            print('Step', step + 1,
                  {key: round(sum(row[key] for row in window) / len(window), 6)
                   for key in window[0]}, flush=True)
    for parameter in decoder.reader.parameters():
        parameter.requires_grad_(False)
    return losses


def main(output, ceval, steps, learning_rate, cross_entropy_weight, contrast_weight, fraction):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    subjects = tuple(CEVAL_SUBJECTS)
    script = Path(__file__).resolve()
    sources = (SOURCE, MODEL / 'model.safetensors', MODEL / 'tokenizer.json',
               MODEL / 'tokenizer_config.json', ROOT / 'data/chinese-foundations.json', script,
               *(ceval / f'{subject}.parquet' for subject in subjects))
    protected = {path: sha(path) for path in sources}
    started = time.perf_counter()
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    configure_fused_state(decoder, originals, fraction)
    if tuple(decoder.layer_indices) != (5, 17):
        raise ValueError(f'Unexpected memory layers: {decoder.layer_indices}')
    questions = list(ceval_questions(ceval, tokenizer))
    _, held_memory = history_cases(organism)
    _, alternate_memory = history_cases(organism, build_alternate_history(organism))
    baseline = evaluate(decoder, tokenizer, organism, ceval,
                        decoder.base.config.max_position_embeddings)
    language = cache_language_targets(decoder, dialogue_cases(tokenizer))
    memory = paired_targets(decoder, tokenizer, organism,
                            history_pairs=training_history_pairs(organism, tokenizer))
    if not language or not memory:
        raise ValueError('Expected language and memory training rows')
    print('Baseline', baseline['summary'], flush=True)
    losses = train_reader(decoder, memory, language, steps, learning_rate,
                          cross_entropy_weight, contrast_weight)
    trained = evaluate(decoder, tokenizer, organism, ceval,
                       decoder.base.config.max_position_embeddings)
    output.mkdir(parents=True, exist_ok=True)
    reader_path = output / 'reader.pt'
    atomic_save({
        'format': 'spora-fused-state-reader-v1',
        'fraction': fraction,
        'layers': list(decoder.layer_indices),
        'source_sha256': protected[SOURCE],
        'base_sha256': protected[MODEL / 'model.safetensors'],
        'state': {name: value.detach().cpu() for name, value in decoder.reader.state_dict().items()},
    }, reader_path)
    if any(sha(path) != digest for path, digest in protected.items()):
        raise ValueError('A protected source changed during training')
    write(output / 'result.json', {
        'format': 'spora-fused-state-reader-diagnostic-v1',
        'fraction': fraction,
        'layers': list(decoder.layer_indices),
        'steps': steps,
        'learning_rate': learning_rate,
        'cross_entropy_weight': cross_entropy_weight,
        'contrast_weight': contrast_weight,
        'language_sequences': len(language),
        'memory_sequences': len(memory),
        'baseline': baseline,
        'trained': trained,
        'held_memory_summary': {
            'rows': len(held_memory),
            'alternate_rows': len(alternate_memory),
        },
        'losses': losses,
        'reader_sha256': sha(reader_path),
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
    parser.add_argument('--fraction', type=float, default=FRACTION)
    args = parser.parse_args()
    if (not args.ceval.is_dir() or args.steps < 1 or args.learning_rate <= 0
            or args.cross_entropy_weight < 0 or args.contrast_weight < 0
            or not 0. <= args.fraction <= 1.):
        parser.error('Expected valid positive steps/rate and nonnegative weights')
    main(args.output, args.ceval, args.steps, args.learning_rate,
         args.cross_entropy_weight, args.contrast_weight, args.fraction)
