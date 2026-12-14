"""Train the native SPORA reader on oracle-selected temporal memory pages."""

import argparse
import random
import time
from pathlib import Path

from audit_awake_automatic_history_routing_20261121 import score, without_slot
from audit_awake_language_layers import load_layer_pair
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from scripts.deepseek_semantic_value_pilot import WORDS
from spora.growing import grow
from spora.internal_memory import observe_sourced
from spora.language_training import atomic_save
from scripts.spora_unknown_state_probe import fresh_controlled_state
from train_awake_fused_state_reader_20261121 import configure_fused_state, editable_reader
from train_awake_temporal_page_router_20261121 import HELD_TEMPLATES, TRAIN_TEMPLATES, prompt_ids, rows_for
from train_awake_internal_page_router_multipage_20261121 import KEYS, NAMES, PAGE_COUNT
from train_awake_dialogue_recovery import memory_logits


SEED = 20261127
TRAIN_OFFSETS = (0, 2, 4, 6)
HELD_OFFSET = 1


class FixedPageRouter(torch.nn.Module):
    expects_sequence = True

    def __init__(self, page):
        super().__init__()
        self.page = page

    def forward(self, hidden, page_count=None):
        if page_count is None:
            page_count = PAGE_COUNT + 1
        if self.page >= page_count:
            raise ValueError('Target page is outside available memory')
        weights = torch.zeros((hidden.shape[0], page_count), device=hidden.device,
                              dtype=torch.float32)
        weights[:, self.page] = 1.
        return weights


def build_offset_state(organism, offset):
    time_count = organism.config.time_count
    state = fresh_controlled_state(organism)
    for _ in range(PAGE_COUNT - 1):
        state = grow(organism, state)
    events = {}
    for page in range(PAGE_COUNT):
        for local, key in enumerate(KEYS):
            value = (page + local + offset) % len(WORDS)
            state, decision = observe_sourced(organism, state, key, value, 'direct', 1.)
            if not decision['current_write']:
                raise ValueError('Target write was rejected')
            events[key, page] = value
        # Fill the complete physical page so later logical pages are real
        # history banks rather than unused allocations.
        for filler in range(time_count - len(KEYS)):
            key = 5 + filler % max(1, organism.config.key_count - 5)
            value = (page + filler + offset + 2) % len(WORDS)
            state, decision = observe_sourced(organism, state, key, value, 'direct', 1.)
            if not decision['current_write']:
                raise ValueError('Filler write was rejected')
    if len(state.pages) != PAGE_COUNT:
        raise ValueError('Unexpected temporal state shape')
    return state, events


def collect_rows(organism, tokenizer):
    training = []
    for offset in TRAIN_OFFSETS:
        state, events = build_offset_state(organism, offset)
        rows = rows_for(organism, tokenizer, state, events, NAMES[:3], KEYS[:3], TRAIN_TEMPLATES)
        training.extend((row, offset) for row in rows)
    state, events = build_offset_state(organism, HELD_OFFSET)
    held = rows_for(organism, tokenizer, state, events, NAMES[3:], KEYS[3:], HELD_TEMPLATES)
    return training, held


def summarize(rows):
    return {
        'rows': len(rows),
        'exact_tokens': sum(row['exact_tokens'] for row in rows),
        'contains_expected': sum(row['contains_expected'] for row in rows),
        'natural_end': sum(row['eos'] for row in rows),
        'mean_first_token_rank': sum(row['first_token_rank'] for row in rows) / len(rows),
    }


@torch.inference_mode()
def evaluate(decoder, tokenizer, rows):
    details = []
    for question, controls, _, page, expected_value, _, _ in rows:
        decoder.attach_page_router(FixedPageRouter(page))
        result = score(decoder, tokenizer, question, WORDS[expected_value],
                      without_slot(controls), 8)
        result.update({'target_page': page, 'oracle_page': page})
        details.append(result)
    return details


def train_reader(decoder, tokenizer, rows, steps, learning_rate):
    parameters = editable_reader(decoder.reader)
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1e-4)
    rng = random.Random(SEED)
    losses = []
    for step in range(steps):
        (question, controls, _, page, expected_value, _, _), offset = rows[rng.randrange(len(rows))]
        decoder.attach_page_router(FixedPageRouter(page))
        prompt = prompt_ids(tokenizer, question)
        target = tokenizer.encode(WORDS[expected_value], add_special_tokens=False)
        target = target + [tokenizer.eos_token_id]
        logits = memory_logits(decoder, prompt, target, without_slot(controls))
        loss = torch.nn.functional.cross_entropy(
            logits, torch.tensor(target, device=logits.device))
        if not bool(torch.isfinite(loss)):
            raise ValueError('Nonfinite reader loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append({'loss': float(loss.detach()), 'timeline_offset': offset,
                       'page': page, 'value': expected_value})
        if (step + 1) % 32 == 0 or step + 1 == steps:
            window = losses[-32:]
            print('Step', step + 1,
                  'mean_loss', sum(row['loss'] for row in window) / len(window), flush=True)
    for parameter in decoder.reader.parameters():
        parameter.requires_grad_(False)
    return losses


def main(output: Path, steps: int, learning_rate: float):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    started = time.perf_counter()
    script = Path(__file__).resolve()
    protected = {path: sha(path) for path in (SOURCE, MODEL / 'model.safetensors', script)}
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    configure_fused_state(decoder, originals, .05)
    if tuple(decoder.layer_indices) != (5, 17):
        raise ValueError(f'Unexpected memory layers: {decoder.layer_indices}')
    initial_reader = Path('runs/awake-fused-state-reader-v2/reader.pt')
    initial_reader_report = read(initial_reader.parent / 'result.json')
    if initial_reader_report.get('reader_sha256') != sha(initial_reader):
        raise ValueError('Initial reader digest mismatch')
    initial_payload = torch.load(initial_reader, map_location='cpu', weights_only=True)
    decoder.reader.load_state_dict(initial_payload['state'], strict=True)
    decoder.eval().requires_grad_(False)
    train_rows, held_rows = collect_rows(organism, tokenizer)
    if not train_rows or not held_rows:
        raise ValueError('Expected nonempty temporal train and held splits')
    before = evaluate(decoder, tokenizer, held_rows)
    print('Before', summarize(before), flush=True)
    losses = train_reader(decoder, tokenizer, train_rows, steps, learning_rate)
    after = evaluate(decoder, tokenizer, held_rows)
    decoder.attach_page_router(None)

    output.mkdir(parents=True, exist_ok=True)
    reader_path = output / 'reader.pt'
    atomic_save({
        'format': 'spora-fused-state-reader-temporal-oracle-v1',
        'fraction': .05,
        'layers': list(decoder.layer_indices),
        'source_sha256': protected[SOURCE],
        'base_sha256': protected[MODEL / 'model.safetensors'],
        'state': {name: value.detach().cpu() for name, value in decoder.reader.state_dict().items()},
    }, reader_path)
    if any(sha(path) != digest for path, digest in protected.items()):
        raise ValueError('A protected source changed during training')
    write(output / 'result.json', {
        'format': 'spora-temporal-oracle-reader-diagnostic-v1',
        'source_sha256': protected[SOURCE],
        'base_sha256': protected[MODEL / 'model.safetensors'],
        'reader_sha256': sha(reader_path),
        'initial_reader_sha256': sha(initial_reader),
        'train_rows': len(train_rows),
        'held_rows': len(held_rows),
        'fraction': .05,
        'train_offsets': list(TRAIN_OFFSETS),
        'held_offset': HELD_OFFSET,
        'steps': steps,
        'learning_rate': learning_rate,
        'before': summarize(before),
        'after': summarize(after),
        'before_rows': before,
        'after_rows': after,
        'losses': losses,
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
        'limitations': [
            'One held identity, one held memory key and one held synthetic timeline offset.',
            'Training and evaluation use oracle page selection and authored questions.',
            'This diagnoses a small reader candidate, not open-domain memory or chat.',
        ],
    })
    print('After', summarize(after), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    args = parser.parse_args()
    if args.steps < 1 or args.learning_rate <= 0:
        parser.error('Expected positive steps and learning rate')
    main(args.output, args.steps, args.learning_rate)
