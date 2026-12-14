"""Train a nonlinear temporal page router with varied Chinese time wording."""

import argparse
import random
import time
from pathlib import Path

from audit_awake_language_layers import load_layer_pair
from audit_awake_automatic_history_routing_20261121 import score, without_slot
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from spora.research_temporal_page_router import TemporalPageRouter
from train_awake_fused_state_reader_20261121 import configure_fused_state
from scripts.deepseek_semantic_value_pilot import WORDS
from scripts.deepseek_spora_memory_answer_distill import _memory_args
from train_awake_internal_page_router_multipage_20261121 import (
    KEYS,
    NAMES,
    PAGE_COUNT,
    build_state,
)
from train_awake_dialogue_recovery import memory_logits


SEED = 20261121
TRAIN_TEMPLATES = (
    ('现在', '现在{name}喜欢喝什么饮料？'),
    ('当前', '当前记录里{name}偏爱哪种饮品？'),
    ('现在', '{name}此时偏爱哪种饮品？'),
    ('当前', '从记录来看，{name}眼下喜欢喝什么？'),
    ('过去0', '最初记录中{name}爱喝什么？'),
    ('过去0', '第一笔记录显示{name}喜欢什么饮料？'),
    ('过去0', '早期那条记录里，{name}喝的是哪种饮料？'),
    ('过去0', '最开始的那次更新中，{name}偏好什么？'),
    ('过去1', '第二轮记录中{name}的饮品偏好是什么？'),
    ('过去1', '第二次记录时{name}喝什么？'),
    ('过去1', '在第二个时间点，{name}喜欢哪种饮品？'),
    ('过去1', '第二次更新时，{name}选择了什么饮料？'),
    ('过去2', '第三轮记录显示{name}喜欢哪种饮品？'),
    ('过去2', '第三次记录里{name}偏爱什么？'),
    ('过去2', '查第三条历史，{name}喝的是哪种？'),
    ('过去2', '第三次写入时，{name}偏爱哪一类饮品？'),
    ('过去3', '第四轮记录中{name}喝什么？'),
    ('过去3', '第四次记录显示{name}喜欢哪种饮料？'),
    ('过去3', '查看第四条历史时，{name}选择了什么？'),
    ('过去3', '第四次更新留下的饮品记录是什么？'),
    ('过去4', '最近一次更新前{name}喜欢喝什么？'),
    ('过去4', '最后一次更正前{name}偏爱什么饮品？'),
    ('过去4', '在最后一次变化之前，{name}的饮品是什么？'),
    ('过去4', '回到最近一次修改之前，{name}喝哪种饮料？'),
)
HELD_TEMPLATES = (
    ('现在', '目前记录中，{name}喜欢喝哪种饮料？'),
    ('现在', '{name}眼下更喜欢什么饮品？'),
    ('过去0', '最早留下的记录里，{name}爱喝什么？'),
    ('过去0', '从头开始看，{name}第一回喝什么？'),
    ('过去1', '第二轮记录中，{name}的饮品偏好是什么？'),
    ('过去1', '回看第二次记录，{name}喝的是哪种？'),
    ('过去2', '第三轮记录里，{name}偏爱什么饮料？'),
    ('过去2', '查看第三次记录，{name}喜欢哪种饮品？'),
    ('过去3', '第四轮记录中{name}喝什么？'),
    ('过去3', '回到第四次记录，{name}偏好什么？'),
    ('过去4', '最近一次更新前，{name}喜欢哪种饮品？'),
    ('过去4', '在最后一次改动之前，{name}爱喝什么？'),
)


def rows_for(organism, tokenizer, state, events, names, keys, templates):
    time_count = organism.config.time_count
    rows = []
    for key, name in zip(keys, names, strict=True):
        for label, template in templates:
            page = 0 if label in ('现在', '当前') else int(label[-1]) + 1
            event_time = 0 if page == 0 else (page - 1) * time_count + list(KEYS).index(key)
            expected_value = events[key, PAGE_COUNT - 1] if page == 0 else events[key, page - 1]
            controls = _memory_args(organism, state, {
                'key': key,
                'intent': 'current' if page == 0 else 'past',
                'event_time': event_time,
            })
            question = template.format(name=name)
            rows.append((question, controls, label, page, expected_value, event_time, key))
    return rows


def prompt_ids(tokenizer, question):
    rendered = tokenizer.apply_chat_template(
        [dict(role='user', content=question)], tokenize=False,
        add_generation_prompt=True,
    ) + '</think>\n\n'
    return tokenizer.encode(rendered, add_special_tokens=False)


def train(router, decoder, tokenizer, rows, steps, learning_rate):
    optimizer = torch.optim.AdamW(router.parameters(), lr=learning_rate, weight_decay=1e-4)
    rng = random.Random(SEED)
    trace = []
    for step in range(steps):
        question, controls, _, page, expected_value, _, key = rows[rng.randrange(len(rows))]
        prompt = prompt_ids(tokenizer, question)
        optimizer.zero_grad(set_to_none=True)
        decoder(input_ids=torch.tensor([prompt], device='cuda'), logits_to_keep=1,
                **without_slot(controls))
        logits = router.last_logits
        if logits is None:
            raise ValueError('Router did not receive query features')
        route_loss = torch.nn.functional.cross_entropy(
            logits, torch.tensor([page], device=logits.device))
        target = tokenizer.encode(WORDS[expected_value], add_special_tokens=False)
        # Keep the generation branch in the loop so page selection remains
        # connected to the actual memory read path during training.
        answer_logits = memory_logits(decoder, prompt, target + [tokenizer.eos_token_id],
                                      without_slot(controls))
        answer_loss = torch.nn.functional.cross_entropy(
            answer_logits, torch.tensor(target + [tokenizer.eos_token_id], device=answer_logits.device))
        loss = route_loss + 0.05 * answer_loss
        if not bool(torch.isfinite(loss)):
            raise ValueError('Nonfinite router loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(router.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        trace.append(float(loss.detach()))
    return trace


@torch.inference_mode()
def evaluate(router, decoder, tokenizer, rows):
    details = []
    for question, controls, _, page, expected_value, _, key in rows:
        prompt = prompt_ids(tokenizer, question)
        decoder(input_ids=torch.tensor([prompt], device='cuda'), logits_to_keep=1,
                **without_slot(controls))
        logits = router.last_logits.detach().float()[0]
        probabilities = logits.softmax(-1)
        prediction = int(logits.argmax())
        expected = WORDS[expected_value]
        row = score(decoder, tokenizer, question, expected, without_slot(controls), 8)
        row.update({
            'target_page': page,
            'predicted_page': prediction,
            'route_correct': prediction == page,
            'target_probability': float(probabilities[page]),
            'expected_value': expected_value,
            'key': key,
        })
        details.append(row)
    return details


def summarize(rows):
    return {
        'rows': len(rows),
        'route_correct': sum(row['route_correct'] for row in rows),
        'route_accuracy': sum(row['route_correct'] for row in rows) / len(rows),
        'exact_tokens': sum(row['exact_tokens'] for row in rows),
        'contains_expected': sum(row['contains_expected'] for row in rows),
        'natural_end': sum(row['eos'] for row in rows),
        'mean_target_probability': sum(row['target_probability'] for row in rows) / len(rows),
    }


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
    state, events = build_state(organism, offset=0)
    train_rows = rows_for(organism, tokenizer, state, events, NAMES[:3], KEYS[:3], TRAIN_TEMPLATES)
    held_state, held_events = build_state(organism, offset=1)
    held_rows = rows_for(organism, tokenizer, held_state, held_events, NAMES[3:], KEYS[3:], HELD_TEMPLATES)
    router = TemporalPageRouter(decoder.base.config.hidden_size, PAGE_COUNT + 1).to('cuda')
    decoder.attach_page_router(router)
    before = evaluate(router, decoder, tokenizer, held_rows)
    router.train()
    trace = train(router, decoder, tokenizer, train_rows, steps, learning_rate)
    router.eval()
    after = evaluate(router, decoder, tokenizer, held_rows)
    router.validate()
    output.mkdir(parents=True, exist_ok=True)
    router_path = output / 'router.pt'
    torch.save({
        'format': TemporalPageRouter.format,
        'config': router.config_dict(),
        'source_sha256': sha(SOURCE),
        'base_sha256': sha(MODEL / 'model.safetensors'),
        'reader_sha256': sha(reader),
        'state': {name: value.detach().cpu() for name, value in router.state_dict().items()},
    }, router_path)
    write(output / 'result.json', {
        'format': 'spora-awake-temporal-page-router-diagnostic-v1',
        'source_sha256': sha(SOURCE),
        'base_sha256': sha(MODEL / 'model.safetensors'),
        'reader_sha256': sha(reader),
        'router_sha256': sha(router_path),
        'config': router.config_dict(),
        'train_rows': len(train_rows),
        'held_rows': len(held_rows),
        'train_offset': 0,
        'held_offset': 1,
        'steps': steps,
        'learning_rate': learning_rate,
        'before': summarize(before),
        'after': summarize(after),
        'before_rows': before,
        'after_rows': after,
        'losses': trace,
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
        'limitations': [
            'Three training identities and one held identity on a bounded five-page timeline.',
            'Entity address and write provenance are supplied by the experiment.',
            'The output target is a fixed development probe and is not a chat evaluation.',
        ],
    })
    print({'before': summarize(before), 'after': summarize(after)}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reader', type=Path,
                        default=Path('runs/awake-fused-state-reader-v2/reader.pt'))
    parser.add_argument('--steps', type=int, default=512)
    parser.add_argument('--learning-rate', type=float, default=.001)
    args = parser.parse_args()
    if args.steps < 1 or args.learning_rate <= 0:
        parser.error('Expected positive steps and learning rate')
    main(args.output, args.reader, args.steps, args.learning_rate)
