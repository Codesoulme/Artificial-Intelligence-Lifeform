"""Train and audit an internal router over several historical pages."""

import argparse
import random
import time
from pathlib import Path

from audit_awake_language_layers import load_layer_pair
from audit_awake_automatic_history_routing_20261121 import score, without_slot
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from scripts.deepseek_semantic_value_pilot import WORDS
from scripts.deepseek_spora_memory_answer_distill import _memory_args
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.growing import grow
from spora.internal_memory import observe_sourced
from spora.language_training import atomic_save
from spora.research_page_router import MemoryPageRouter
from train_awake_fused_state_reader_20261121 import configure_fused_state
from train_awake_dialogue_recovery import memory_logits


SEED = 20261121
PAGE_COUNT = 5
KEYS = (1, 2, 3, 4)
NAMES = ('小林', '阿宁', '小陈', '小杨')
TRAIN_TEMPLATES = (
    'current', '{name}现在最喜欢喝什么饮料？',
    'past0', '{name}最早那次偏爱喝什么？',
    'past1', '{name}在第二次记录时偏爱喝什么？',
    'past2', '{name}在第三次记录时偏爱喝什么？',
    'past3', '{name}在第四次记录时偏爱喝什么？',
    'past4', '{name}在最近一次更正前偏爱喝什么？',
)
HELD_TEMPLATES = (
    'current', '目前记录中，{name}喜欢喝哪种饮料？',
    'past0', '最初留下的记录里，{name}爱喝什么？',
    'past1', '第二轮记录中，{name}的饮品偏好是什么？',
    'past2', '第三轮记录显示{ name }喜欢什么饮品？'.replace('{ name }', '{name}'),
    'past3', '第四轮记录中{ name }喝什么？'.replace('{ name }', '{name}'),
    'past4', '最近一次更新前，{name}喜欢哪种饮品？',
)


def build_state(organism, offset=0):
    if type(offset) is not int:
        raise ValueError('Integer timeline offset required')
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
        # Fill the complete physical page. The model's time_count is the
        # storage boundary; a smaller local constant would alias all pages.
        for filler in range(time_count - len(KEYS)):
            key = 5 + filler % max(1, organism.config.key_count - 5)
            value = (page + filler + offset + 2) % len(WORDS)
            state, decision = observe_sourced(organism, state, key, value, 'direct', 1.)
            if not decision['current_write']:
                raise ValueError('Filler write was rejected')
    if len(state.pages) != PAGE_COUNT or state.cursor != PAGE_COUNT * time_count:
        raise ValueError('Unexpected multipage state shape')
    return state, events


def rows_for(organism, tokenizer, state, events, names, keys, templates):
    time_count = organism.config.time_count
    rows = []
    for key, name in zip(keys, names, strict=True):
        for index in range(6):
            label = 0 if index == 0 else index
            page = None if index == 0 else index - 1
            question = templates[index * 2 + 1].format(name=name)
            event_time = 0 if page is None else page * time_count + list(KEYS).index(key)
            expected_value = events[key, PAGE_COUNT - 1] if page is None else events[key, page]
            controls = _memory_args(organism, state, {
                'key': key, 'intent': 'current' if page is None else 'past',
                'event_time': event_time,
            })
            target = tokenizer.encode(WORDS[expected_value], add_special_tokens=False)
            target.append(tokenizer.eos_token_id)
            rows.append((question, controls, target, label))
    return rows


def train(router, decoder, rows, steps, learning_rate):
    optimizer = torch.optim.AdamW(router.parameters(), lr=learning_rate, weight_decay=0.)
    rng = random.Random(SEED)
    trace = []
    for step in range(steps):
        question, controls, target, label = rows[rng.randrange(len(rows))]
        prompt = decoder._router_tokenizer(question)  # installed by main for a stable prompt contract
        memory = without_slot(controls)
        optimizer.zero_grad(set_to_none=True)
        decoder(input_ids=torch.tensor([prompt], device='cuda'), logits_to_keep=1, **memory)
        route_logits = router.last_logits
        if route_logits is None:
            raise ValueError('Router did not receive prompt features')
        route_loss = torch.nn.functional.cross_entropy(
            route_logits, torch.tensor([label], device=route_logits.device))
        logits = memory_logits(decoder, prompt, target, memory)
        answer_loss = torch.nn.functional.cross_entropy(logits, torch.tensor(target, device=logits.device))
        loss = route_loss + .25 * answer_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(router.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        trace.append(float(loss.detach()))
        if (step + 1) % 32 == 0 or step + 1 == steps:
            print('Step', step + 1, 'loss', sum(trace[-32:]) / min(32, len(trace)), flush=True)
    return trace


@torch.inference_mode()
def evaluate(decoder, tokenizer, organism, rows):
    result = []
    for question, controls, target, _ in rows:
        expected = tokenizer.decode(target[:-1], skip_special_tokens=True)
        result.append(score(decoder, tokenizer, question, expected, without_slot(controls), 8))
    return result


def summary(rows):
    return {'rows': len(rows), 'exact_tokens': sum(r['exact_tokens'] for r in rows),
            'contains_expected': sum(r['contains_expected'] for r in rows),
            'natural_end': sum(r['eos'] for r in rows),
            'mean_first_token_rank': sum(r['first_token_rank'] for r in rows) / len(rows)}


def main(output: Path, reader: Path, steps: int, learning_rate: float):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    started = time.perf_counter()
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    reader_report = read(reader.parent / 'result.json')
    if reader_report.get('reader_sha256') != sha(reader):
        raise ValueError('Reader digest mismatch')
    configure_fused_state(decoder, originals, reader_report['fraction'])
    payload = torch.load(reader, map_location='cpu', weights_only=True)
    decoder.reader.load_state_dict(payload['state'], strict=True)
    decoder.eval().requires_grad_(False)
    decoder._router_tokenizer = lambda question: tokenizer.encode(
        tokenizer.apply_chat_template([dict(role='user', content=question)], tokenize=False,
                                      add_generation_prompt=True) + '</think>\n\n',
        add_special_tokens=False)
    state, events = build_state(organism)
    train_rows = rows_for(organism, tokenizer, state, events, NAMES[:2], KEYS[:2], TRAIN_TEMPLATES)
    held_rows = rows_for(organism, tokenizer, state, events, NAMES[2:], KEYS[2:], HELD_TEMPLATES)
    router = MemoryPageRouter(decoder.base.config.hidden_size, max_pages=PAGE_COUNT + 1).to('cuda')
    decoder.attach_page_router(router)
    router.eval()
    before = evaluate(decoder, tokenizer, organism, held_rows)
    router.train()
    trace = train(router, decoder, train_rows, steps, learning_rate)
    router.eval()
    after = evaluate(decoder, tokenizer, organism, held_rows)
    router.validate()
    output.mkdir(parents=True, exist_ok=True)
    router_path = output / 'router.pt'
    atomic_save({'format': MemoryPageRouter.format, 'config': router.config_dict(),
                 'source_sha256': sha(SOURCE), 'base_sha256': sha(MODEL / 'model.safetensors'),
                 'reader_sha256': sha(reader),
                 'state': {name: value.detach().cpu() for name, value in router.state_dict().items()}}, router_path)
    write(output / 'result.json', {
        'format': 'spora-internal-page-router-multipage-diagnostic-v1',
        'source_sha256': sha(SOURCE), 'base_sha256': sha(MODEL / 'model.safetensors'),
        'reader_sha256': sha(reader), 'router_sha256': sha(router_path),
        'config': router.config_dict(), 'page_count': PAGE_COUNT,
        'train_rows': len(train_rows), 'held_rows': len(held_rows), 'steps': steps,
        'learning_rate': learning_rate, 'before': summary(before), 'after': summary(after),
        'before_rows': before, 'after_rows': after, 'losses': trace,
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
        'limitations': ['Two held identities and one bounded five-page synthetic timeline.',
                        'Entity address and write provenance are supplied by the experiment.',
                        'This is not an open-world temporal-language evaluation.'],
    })
    print({'before': summary(before), 'after': summary(after)}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reader', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=.002)
    args = parser.parse_args()
    if args.steps < 1 or args.learning_rate <= 0:
        parser.error('Expected positive steps and learning rate')
    main(args.output, args.reader, args.steps, args.learning_rate)
