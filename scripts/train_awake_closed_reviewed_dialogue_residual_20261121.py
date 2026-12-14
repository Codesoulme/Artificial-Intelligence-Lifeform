"""Train a zero-init residual on reviewed Chinese answers without fake rationale."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import train_awake_reviewed_dialogue_residual_20261121 as parent


OUTPUT_FORMAT = 'spora-original-closed-reviewed-dialogue-residual-v1'


def closed_reviewed_cases(tokenizer):
    suffix = tokenizer.encode('</think>\n\n', add_special_tokens=False)
    rows = []
    seen = set()
    for name in ('teacher.jsonl', 'foundations.jsonl'):
        with (parent.CURRICULUM / name).open(encoding='utf-8') as stream:
            for line in stream:
                record = json.loads(line)
                messages = record.get('messages')
                if not isinstance(messages, list):
                    raise ValueError(f'Invalid messages in {name}')
                history = []
                for message in messages:
                    if message.get('role') == 'assistant':
                        if not history or history[-1].get('role') != 'user':
                            raise ValueError(f'Unexpected assistant boundary in {name}')
                        rendered = tokenizer.apply_chat_template(
                            history, tokenize=False, add_generation_prompt=True)
                        prompt = tokenizer.encode(rendered, add_special_tokens=False) + suffix
                        target = tokenizer.encode(message['content'], add_special_tokens=False)
                        target.append(tokenizer.eos_token_id)
                        if len(prompt) + len(target) <= parent.LIMIT:
                            key = (tuple(prompt), tuple(target))
                            if key not in seen:
                                rows.append((message['content'], prompt, target))
                                seen.add(key)
                    history.append(message)
    if len(rows) < 80:
        raise ValueError(f'Closed reviewed curriculum unexpectedly small: {len(rows)}')
    return rows


def main(output, ceval, steps, learning_rate, teacher_weight, prose_weight,
         train_layers, residual_penalty):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    sources = (parent.SOURCE, parent.MODEL / 'model.safetensors',
               parent.MODEL / 'tokenizer.json', parent.MODEL / 'tokenizer_config.json',
               parent.CURRICULUM / 'teacher.jsonl', parent.CURRICULUM / 'foundations.jsonl',
               parent.ROOT / 'data/chinese-foundations.json', script,
               *(ceval / f'{subject}.parquet' for subject in parent.CEVAL_SUBJECTS))
    protected = {path: parent.sha(path) for path in sources}
    started = time.perf_counter()
    decoder, tokenizer, originals, _, organism, _ = parent.load_layer_pair()
    parent.switch(decoder, originals)
    questions = list(parent.ceval_questions(ceval, tokenizer))
    _, held_memory = parent.history_cases(organism)
    changed = [(key, name, (earlier + 2) % 8, (current + 2) % 8)
               for key, name, earlier, current in parent.HISTORY]
    _, alternate_memory = parent.history_cases(organism, changed)
    reviewed = closed_reviewed_cases(tokenizer)
    prose = [(prompt, target, teacher) for prompt, target, teacher in parent.cache_teacher(
        decoder, [(None, prompt, target) for prompt, target in parent.prose_cases(tokenizer)])]
    replay = parent.paired_targets(decoder, tokenizer, organism)
    teacher = parent.cache_teacher(decoder, reviewed)
    language = [(prompt, target, teacher_row)
                for (_, prompt, target), (_, _, teacher_row) in zip(reviewed, teacher, strict=True)]
    zero = parent.evaluate_with_value_switches(
        decoder, tokenizer, held_memory, alternate_memory, questions,
        decoder.base.config.max_position_embeddings)
    adapters = parent.attach_adapters(decoder)
    zero_after_attach = parent.evaluate_with_value_switches(
        decoder, tokenizer, held_memory, alternate_memory, questions,
        decoder.base.config.max_position_embeddings)
    if zero_after_attach != zero:
        raise ValueError('Zero initialized adapters changed the control behavior')
    losses = parent.train(decoder, adapters, language, prose, replay, steps, learning_rate,
                          teacher_weight, prose_weight, train_layers, residual_penalty)
    trained = parent.evaluate_with_value_switches(
        decoder, tokenizer, held_memory, alternate_memory, questions,
        decoder.base.config.max_position_embeddings)
    adapter_hashes = {}
    for index, group in adapters.items():
        path = output / f'layer-{index}-residuals.pt'
        parent.atomic_save({
            'format': OUTPUT_FORMAT,
            'layer': index,
            'rank': 8,
            'source_sha256': protected[parent.SOURCE],
            'base_sha256': protected[parent.MODEL / 'model.safetensors'],
            'state': {name: {'down': module.down.detach().cpu(), 'up': module.up.detach().cpu()}
                      for name, module in group.items()},
        }, path)
        adapter_hashes[str(index)] = parent.sha(path)
    if any(parent.sha(path) != digest for path, digest in protected.items()):
        raise ValueError('A protected source changed during training')
    parent.write(output / 'result.json', {
        'format': 'spora-original-closed-reviewed-dialogue-residual-diagnostic-v1',
        'layers': parent.LAYERS, 'rank': 8, 'steps': steps,
        'learning_rate': learning_rate, 'teacher_weight': teacher_weight,
        'prose_weight': prose_weight, 'train_layers': sorted(train_layers),
        'residual_penalty': residual_penalty,
        'closed_dialogue_sequences': len(reviewed),
        'closed_dialogue_target_tokens': sum(len(row[2]) for row in reviewed),
        'prose_sequences': len(prose), 'memory_sequences': len(replay),
        'zero_initialized': zero['summary'], 'trained': trained['summary'],
        'losses': losses, 'adapter_sha256': adapter_hashes,
        'sources': {str(path): digest for path, digest in protected.items()},
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': parent.torch.cuda.max_memory_allocated(),
        'limitations': [
            'Closed-answer training removes the synthetic rationale prefix; it is not a proof that reasoning is unnecessary.',
            'The reviewed curriculum is small and partially authored.',
            'This candidate is a residual experiment and is not installed into the formal checkpoint.',
        ],
    })
    print('Zero initialized', zero['summary'], flush=True)
    print('Trained', trained['summary'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ceval', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=1024)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--teacher-weight', type=float, default=.05)
    parser.add_argument('--prose-weight', type=float, default=.2)
    parser.add_argument('--train-layers', type=int, nargs='+', default=list(parent.LAYERS))
    parser.add_argument('--residual-penalty', type=float, default=0.)
    args = parser.parse_args()
    if (args.steps < 1 or args.learning_rate <= 0 or args.teacher_weight < 0
            or args.prose_weight < 0 or args.residual_penalty < 0
            or not set(args.train_layers).issubset(parent.LAYERS)):
        parser.error('Expected positive steps, learning rate, and nonnegative weights')
    if not args.ceval.is_dir() or not parent.CURRICULUM.is_dir():
        parser.error('Expected existing data directories')
    main(args.output, args.ceval, args.steps, args.learning_rate, args.teacher_weight,
         args.prose_weight, set(args.train_layers), args.residual_penalty)
