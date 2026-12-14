"""Audit temporal memory on a new key, entity and query wording."""

import argparse
import time
from pathlib import Path

from audit_awake_automatic_history_routing_20261121 import prompt_ids, score, without_slot
from audit_awake_language_layers import load_layer_pair
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from scripts.deepseek_semantic_value_pilot import WORDS
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.growing import grow
from spora.internal_memory import observe_sourced
from spora.research_temporal_page_router import TemporalPageRouter
from train_awake_fused_state_reader_20261121 import configure_fused_state
from train_awake_temporal_oracle_reader_20261127 import FixedPageRouter
from train_awake_dialogue_recovery import memory_logits


PAGE_COUNT = 5
TARGET_KEY = 5
TARGET_NAME = '小周'
OFFSET = 3


def build_state(organism):
    time_count = organism.config.time_count
    if TARGET_KEY >= organism.config.key_count:
        raise ValueError('Independent key is outside the model domain')
    state = fresh_controlled_state(organism)
    for _ in range(PAGE_COUNT - 1):
        state = grow(organism, state)
    events = {}
    for page in range(PAGE_COUNT):
        value = (page + OFFSET) % len(WORDS)
        state, decision = observe_sourced(organism, state, TARGET_KEY, value, 'direct', 1.)
        if not decision['current_write']:
            raise ValueError('Target write was rejected')
        events[page] = value
        for filler in range(time_count - 1):
            key = 6 + filler % max(1, organism.config.key_count - 6)
            value = (page + filler + OFFSET + 5) % len(WORDS)
            state, decision = observe_sourced(organism, state, key, value, 'direct', 1.)
            if not decision['current_write']:
                raise ValueError('Filler write was rejected')
    if state.cursor != PAGE_COUNT * time_count:
        raise ValueError('Unexpected independent challenge extent')
    return state, events


TEMPLATES = (
    ('current', '记录到现在，{name}偏好什么饮品？'),
    ('past0', '早先那一页里，{name}选了哪样饮料？'),
    ('past1', '在第二个记录点，{name}喝的是哪种？'),
    ('past2', '查阅第三个时间点，{name}喜欢什么？'),
    ('past3', '第四个历史时刻的饮品记录是什么？'),
    ('past4', '最后一次更新之前，{name}喝什么？'),
)


def rows_for(organism, tokenizer, state, events):
    rows = []
    time_count = organism.config.time_count
    for label, template in TEMPLATES:
        page = 0 if label == 'current' else int(label[-1]) + 1
        event_time = 0 if page == 0 else (page - 1) * time_count
        expected = events[PAGE_COUNT - 1] if page == 0 else events[page - 1]
        controls = {
            'memory_state': state,
            **__import__('scripts.deepseek_spora_memory_answer_distill', fromlist=['_memory_args'])
            ._memory_args(organism, state, {'key': TARGET_KEY,
                                             'intent': 'current' if page == 0 else 'past',
                                             'event_time': event_time}),
        }
        rows.append((template.format(name=TARGET_NAME), controls, page, expected))
    return rows


@torch.inference_mode()
def main(output: Path, reader: Path, router_path: Path):
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    reader_report = read(reader.parent / 'result.json')
    router_report = read(router_path.parent / 'result.json')
    if reader_report.get('reader_sha256') != sha(reader):
        raise ValueError('Reader digest mismatch')
    if router_report.get('router_sha256') != sha(router_path):
        raise ValueError('Router digest mismatch')
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    configure_fused_state(decoder, originals, reader_report['fraction'])
    decoder.reader.load_state_dict(torch.load(reader, map_location='cpu', weights_only=True)['state'], strict=True)
    router_payload = torch.load(router_path, map_location='cpu', weights_only=True)
    config = router_payload['config']
    router = TemporalPageRouter(config['hidden_width'], config['max_pages'], config['bottleneck']).to('cuda').eval()
    router.load_state_dict(router_payload['state'], strict=True)
    decoder.attach_page_router(router)
    state, events = build_state(organism)
    rows = rows_for(organism, tokenizer, state, events)
    details = []
    for question, controls, target_page, expected_value in rows:
        memory = without_slot(controls)
        prompt = prompt_ids(tokenizer, question)
        decoder(input_ids=torch.tensor([prompt], device='cuda'), logits_to_keep=1, **memory)
        route_logits = router.last_logits.detach().float()[0]
        predicted_page = int(route_logits.argmax())
        result = score(decoder, tokenizer, question, WORDS[expected_value], memory, 8)
        result.update({'target_page': target_page, 'predicted_page': predicted_page,
                       'route_correct': predicted_page == target_page,
                       'expected_value': WORDS[expected_value]})
        details.append(result)
    oracle = []
    for question, controls, target_page, expected_value in rows:
        decoder.attach_page_router(FixedPageRouter(target_page))
        result = score(decoder, tokenizer, question, WORDS[expected_value],
                       without_slot(controls), 8)
        result.update({'target_page': target_page, 'expected_value': WORDS[expected_value]})
        oracle.append(result)
    decoder.attach_page_router(None)
    write(output, {
        'format': 'spora-awake-temporal-independent-challenge-v1',
        'source_sha256': sha(SOURCE),
        'base_sha256': sha(MODEL / 'model.safetensors'),
        'reader_sha256': sha(reader),
        'router_sha256': sha(router_path),
        'target_key': TARGET_KEY,
        'target_name': TARGET_NAME,
        'offset': OFFSET,
        'learned': details,
        'oracle': oracle,
        'learned_summary': {
            'route_correct': sum(row['route_correct'] for row in details),
            'contains_expected': sum(row['contains_expected'] for row in details),
            'exact_tokens': sum(row['exact_tokens'] for row in details),
        },
        'oracle_summary': {
            'contains_expected': sum(row['contains_expected'] for row in oracle),
            'exact_tokens': sum(row['exact_tokens'] for row in oracle),
        },
        'seconds': time.perf_counter() - started,
        'limitations': [
            'Six authored questions and one new entity/key remain a small diagnostic.',
            'The memory address and write provenance are supplied by the experiment.',
            'This does not establish open-domain temporal chat.',
        ],
    })
    print({'learned': {key: sum(row[key] for row in details)
                       for key in ('route_correct', 'contains_expected', 'exact_tokens')},
           'oracle': {key: sum(row[key] for row in oracle)
                     for key in ('contains_expected', 'exact_tokens')}}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reader', type=Path, required=True)
    parser.add_argument('--router', type=Path, required=True)
    args = parser.parse_args()
    main(args.output, args.reader, args.router)
