"""Train a sequence-level memory output head on frozen decoder evidence."""

import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.nn import functional as F

from scripts import audit_awake_temporal_router_output_adapter_20261121 as probe
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, write
from spora.memory_output import MemorySequenceLogitsProcessor, MemorySequenceOutputAdapter
from spora.research_temporal_page_router import TemporalPageRouter
from train_awake_fused_state_reader_20261121 import configure_fused_state


SEED = 20261121


def rows_for(organism, state, events, names, keys):
    rows = []
    for key, name in zip(keys, names, strict=True):
        for index in range(6):
            page = 0 if index == 0 else index
            event_time = 0 if page == 0 else (page - 1) * probe.TIME_COUNT + list(probe.KEYS).index(key)
            value = events[key, probe.PAGE_COUNT - 1] if page == 0 else events[key, page - 1]
            question = probe.HELD_TEMPLATES[index * 2 + 1].format(name=name)
            controls = probe._memory_args(organism, state, {
                'key': key, 'intent': 'current' if page == 0 else 'past',
                'event_time': event_time,
            })
            rows.append((question, controls, page, event_time, value, key))
    return rows


def cache_examples(decoder, tokenizer, organism, state, rows):
    cached = []
    max_tokens = 1
    for question, controls, page, event_time, value, key in rows:
        prompt = probe.prompt_ids(tokenizer, question)
        target = tokenizer.encode(probe.WORDS[value], add_special_tokens=False)
        target.append(tokenizer.eos_token_id)
        inputs = torch.tensor([prompt + target[:-1]], device='cuda')
        with torch.inference_mode():
            output = decoder(input_ids=inputs, logits_to_keep=len(target), **controls)
            memory, native = probe.evidence(organism, state, key, page, event_time)
        logits = output.logits[0].float().cpu()
        cached.append({'question': question, 'controls': controls, 'prompt': prompt,
                       'target': target, 'memory': memory.detach().float().cpu(),
                       'native': native, 'page': page, 'value': value,
                       'key': key, 'base_logits': logits})
        max_tokens = max(max_tokens, len(target))
    return cached, max_tokens


def train(adapter, examples, steps, learning_rate):
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=learning_rate, weight_decay=1e-4)
    rng = random.Random(SEED)
    losses = []
    for step in range(steps):
        example = examples[rng.randrange(len(examples))]
        memory = example['memory'].to('cuda')
        base_logits = example['base_logits'].to('cuda')
        target = torch.tensor(example['target'], dtype=torch.long, device='cuda')
        bias = adapter(memory).float()[0, :len(target)]
        logits = base_logits + bias
        loss = torch.stack([F.cross_entropy(logits[index:index + 1], target[index:index + 1])
                            for index in range(len(target))]).mean()
        loss = loss + 1e-4 * adapter.value_to_rank.weight.square().mean()
        if not bool(torch.isfinite(loss)):
            raise ValueError('Nonfinite sequence output loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if step in (0, 31, 127, steps - 1):
            losses.append({'step': step + 1, 'loss': float(loss.detach())})
    return losses


@torch.inference_mode()
def evaluate(adapter, decoder, tokenizer, organism, state, examples):
    rows = []
    for example in examples:
        prompt, predicted_page, confidence = probe.route_page(
            decoder, tokenizer, example['controls'], example['question'])
        predicted_time = (0 if predicted_page == 0 else
                          (predicted_page - 1) * probe.TIME_COUNT + list(probe.KEYS).index(example['key']))
        memory, native = probe.evidence(organism, state, example['key'], predicted_page, predicted_time)
        bias = adapter(memory).float()[0]
        processor = MemorySequenceLogitsProcessor(bias, len(prompt))
        memory_args = probe.without_slot(example['controls'])
        memory_args['use_cache'] = False
        generated = decoder.generate(
            input_ids=torch.tensor([prompt], device='cuda'),
            attention_mask=torch.ones((1, len(prompt)), dtype=torch.long, device='cuda'),
            max_new_tokens=adapter.max_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            logits_processor=[processor], **memory_args,
        )
        tokens = generated[0, len(prompt):].tolist()
        expected_tokens = example['target']
        answer = tokenizer.decode(tokens, skip_special_tokens=True).strip()
        rows.append({
            'question': example['question'], 'target_page': example['page'],
            'predicted_page': predicted_page, 'route_correct': predicted_page == example['page'],
            'route_confidence': confidence, 'target': probe.WORDS[example['value']],
            'native_value': probe.WORDS[native], 'native_correct': native == example['value'],
            'answer': answer, 'tokens': tokens, 'expected_tokens': expected_tokens,
            'exact_tokens': tokens == expected_tokens,
            'contains_expected': probe.WORDS[example['value']] in answer,
        })
    return rows


def main(output: Path, reader: Path, router_dir: Path, steps: int, learning_rate: float):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    started = time.perf_counter()
    decoder, tokenizer, originals, _, organism, _ = probe.load_layer_pair()
    reader_report = read(reader.parent / 'result.json')
    if reader_report.get('reader_sha256') != sha(reader):
        raise ValueError('Reader digest mismatch')
    configure_fused_state(decoder, originals, reader_report['fraction'])
    reader_payload = torch.load(reader, map_location='cpu', weights_only=True)
    decoder.reader.load_state_dict(reader_payload['state'], strict=True)
    router_dir = router_dir.resolve()
    router_report = read(router_dir / 'result.json')
    router_path = router_dir / 'router.pt'
    if router_report.get('router_sha256') != sha(router_path):
        raise ValueError('Router digest mismatch')
    router_payload = torch.load(router_path, map_location='cpu', weights_only=True)
    config = router_payload['config']
    if config.get('format') != TemporalPageRouter.format:
        raise ValueError('Expected temporal router')
    router = TemporalPageRouter(config['hidden_width'], config['max_pages'], config['bottleneck']).to('cuda').eval()
    router.load_state_dict(router_payload['state'], strict=True)
    decoder.attach_page_router(router)
    decoder.eval().requires_grad_(False)
    state, events = probe.build_state(organism)
    train_rows = rows_for(organism, state, events, probe.NAMES[:2], probe.KEYS[:2])
    held_rows = rows_for(organism, state, events, probe.NAMES[2:], probe.KEYS[2:])
    train_examples, max_tokens = cache_examples(decoder, tokenizer, organism, state, train_rows)
    held_examples, held_max_tokens = cache_examples(decoder, tokenizer, organism, state, held_rows)
    adapter = MemorySequenceOutputAdapter(organism.config.value_count, decoder.base.config.vocab_size,
                                          max_tokens=max(max_tokens, held_max_tokens), rank=16).to('cuda')
    losses = train(adapter, train_examples, steps, learning_rate)
    adapter.eval()
    evaluated = evaluate(adapter, decoder, tokenizer, organism, state, held_examples)
    output.mkdir(parents=True, exist_ok=True)
    adapter_path = output / 'adapter.pt'
    torch.save({'format': MemorySequenceOutputAdapter.format, 'config': adapter.config_dict(),
                'base_sha256': sha(MODEL / 'model.safetensors'), 'reader_sha256': sha(reader),
                'router_sha256': sha(router_path),
                'state': {name: value.detach().cpu() for name, value in adapter.state_dict().items()}}, adapter_path)
    result = {
        'format': 'spora-awake-memory-sequence-output-diagnostic-v1',
        'source_sha256': sha(SOURCE), 'base_sha256': sha(MODEL / 'model.safetensors'),
        'reader_sha256': sha(reader), 'router_sha256': sha(router_path),
        'adapter_sha256': sha(adapter_path), 'config': adapter.config_dict(),
        'train_rows': len(train_examples), 'held_rows': len(held_examples),
        'steps': steps, 'learning_rate': learning_rate, 'losses': losses,
        'route_correct': sum(row['route_correct'] for row in evaluated),
        'native_correct': sum(row['native_correct'] for row in evaluated),
        'exact_tokens': sum(row['exact_tokens'] for row in evaluated),
        'contains_expected': sum(row['contains_expected'] for row in evaluated),
        'rows': evaluated, 'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
        'limitations': [
            'Two training identities and two held identities on a bounded beverage vocabulary.',
            'The sequence head is trained on frozen decoder logits and does not improve open-domain chat.',
            'Entity address and temporal page routing remain controlled research inputs.',
            'The candidate is not installed into a durable checkpoint.',
        ],
    }
    write(output / 'result.json', result)
    print({key: result[key] for key in
           ('train_rows', 'held_rows', 'route_correct', 'native_correct', 'exact_tokens', 'contains_expected')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reader', type=Path, default=Path('runs/awake-fused-state-reader-v2/reader.pt'))
    parser.add_argument('--router', type=Path, default=Path('runs/awake-temporal-page-router-v2'))
    parser.add_argument('--steps', type=int, default=512)
    parser.add_argument('--learning-rate', type=float, default=.01)
    args = parser.parse_args()
    if args.steps < 1 or args.learning_rate <= 0:
        parser.error('Expected positive steps and learning rate')
    main(args.output, args.reader, args.router, args.steps, args.learning_rate)
