"""Compare temporal routing and recall after swapping stored facts."""

import argparse
import random
import time
from pathlib import Path

from audit_awake_automatic_history_routing_20261121 import prompt_ids, score, without_slot
from audit_awake_language_layers import load_layer_pair
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from scripts.deepseek_semantic_value_pilot import WORDS
from scripts.deepseek_spora_memory_answer_distill import _memory_args
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.growing import grow, query
from spora.internal_memory import enable_event_key_index, enable_independent_provenance, observe_sourced
from spora.research_temporal_page_router import TemporalPageRouter
from spora.revision_routing import select_latest_revision
from train_awake_fused_state_reader_20261121 import configure_fused_state


ENTITIES = ((19, '林晓禾'), (42, '顾雨桐'), (58, '许晨安'))
QUESTIONS = (
    ('current', None, '到今天为止，{name}最爱喝的是什么？'),
    ('first', 0, '刚开始登记那会儿，{name}选了什么喝的？'),
    ('second', 1, '按先后顺序找{name}的第二笔饮品记录，写的是什么？'),
    ('third', 2, '往前翻到第三笔，{name}报的是哪种饮料？'),
    ('fourth', 3, '第四回登记时，{name}说想喝什么？'),
    ('fifth', 4, '第五笔记录对应的是{name}喜欢喝的哪一种？'),
    ('before_last_update', 3, '{name}上回把饮品偏好改掉以前，填的是哪一种？'),
)
PAGE_COUNT = 5


def assignments():
    rng = random.Random(17637)
    first = {key: rng.sample(range(len(WORDS)), PAGE_COUNT) for key, _ in ENTITIES}
    second = {key: values[2:] + values[:2] for key, values in first.items()}
    return first, second


def build_state(organism, values, last_pages=None):
    state = fresh_controlled_state(organism)
    if last_pages is not None:
        state = enable_independent_provenance(organism, enable_event_key_index(organism, state))
    state = grow(organism, state, pages=PAGE_COUNT - 1)
    width = organism.config.time_count
    filler_keys = [key for key in range(organism.config.key_count) if key not in values]
    timestamps = {}
    for page in range(PAGE_COUNT):
        for local in range(width):
            target_key = ENTITIES[local][0] if local < len(ENTITIES) else None
            is_revision = target_key is not None and (last_pages is None or page <= last_pages[target_key])
            is_repeat = last_pages is not None and page == PAGE_COUNT - 1 and len(ENTITIES) <= local < 2 * len(ENTITIES)
            if is_revision:
                key = target_key
                value = values[key][page]
            elif is_repeat:
                key = ENTITIES[local - len(ENTITIES)][0]
                value = values[key][last_pages[key]]
            else:
                key = filler_keys[(local - len(ENTITIES)) % len(filler_keys)]
                value = (3 * local + page) % len(WORDS)
            state, decision = observe_sourced(organism, state, key, value, 'direct', 1.)
            if is_revision:
                expected_action = 'new' if page == 0 else 'correct'
                if decision['action'] != expected_action or not decision['current_write']:
                    raise ValueError(f'Observation for {key} on page {page} was not {expected_action}')
                timestamps[key, page] = decision['history_time']
            elif is_repeat and (decision['action'] not in ('repeat', 'support') or decision['current_write']):
                raise ValueError('The duplicate observation unexpectedly changed the current value')
    if state.cursor != PAGE_COUNT * width:
        raise ValueError('Incomplete timeline')
    return state, timestamps


def summarize(rows):
    by_prompt = {}
    for row in rows:
        by_prompt.setdefault((row['key'], row['intent']), []).append(row)
    return {
        'answers': sum(row['exact_tokens'] for row in rows), 'total': len(rows),
        'both_worlds_correct': sum(len(pair) == 2 and all(r['exact_tokens'] for r in pair)
                                   for pair in by_prompt.values()),
        'prompt_pairs': len(by_prompt),
    }


@torch.inference_mode()
def main(output, reader, router_path, latest_correction_only=False):
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    reader_report = read(reader.parent / 'result.json')
    router_report = read(router_path.parent / 'result.json')
    reader_digest, router_digest = sha(reader), sha(router_path)
    if (reader_report['reader_sha256'] != reader_digest
            or router_report['reader_sha256'] != reader_digest
            or router_report['router_sha256'] != router_digest):
        raise ValueError('Reader and router checkpoint provenance mismatch')
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    configure_fused_state(decoder, originals, reader_report['fraction'])
    decoder.reader.load_state_dict(torch.load(reader, map_location='cpu', weights_only=True)['state'])
    payload = torch.load(router_path, map_location='cpu', weights_only=True)
    config = payload['config']
    if config['format'] != TemporalPageRouter.format or config['max_pages'] != PAGE_COUNT + 1:
        raise ValueError('Unexpected router format or page count')
    router = TemporalPageRouter(config['hidden_width'], config['max_pages'], config['bottleneck']).to('cuda').eval()
    router.load_state_dict(payload['state'])
    rows = {condition: [] for condition in ('soft', 'top_one', 'correct_page', 'memory_off')}
    if latest_correction_only:
        rows['resolved_revision'] = []
    observed = []
    device = next(organism.parameters()).device
    for world, values in enumerate(assignments()):
        last_pages = ({key: 3 + ((i + world) % 2) for i, (key, _) in enumerate(ENTITIES)}
                      if latest_correction_only else None)
        state, timestamps = build_state(organism, values, last_pages)
        for key, name in ENTITIES:
            questions = (('before_last_update', last_pages[key] - 1, QUESTIONS[-1][2]),) if last_pages else QUESTIONS
            for intent, page, template in questions:
                current = page is None
                value = values[key][-1 if current else page]
                question = template.format(name=name)
                event_time = 0 if current else timestamps[key, page]
                controls = _memory_args(organism, state, {
                    'key': key, 'intent': 'current' if current else 'past', 'event_time': event_time,
                })
                target_page = int(controls['memory_slots'].item())
                keys, modes, times = [torch.tensor([x], device=device) for x in (key, int(not current), event_time)]
                native_value = int(query(organism, state, keys, modes, times).argmax(-1).item())
                observed.append(native_value == value)
                soft_controls = without_slot(controls)
                decoder.attach_page_router(router)
                inputs = torch.tensor([prompt_ids(tokenizer, question)], device='cuda')
                decoder(input_ids=inputs, logits_to_keep=1, **soft_controls)
                probabilities = router.last_logits[0].float().softmax(-1)
                predicted_page = int(probabilities.argmax().item())
                info = dict(world=world, key=key, intent=intent, target_page=target_page,
                            predicted_page=predicted_page, expected_value=value, native_value=native_value,
                            route_correct=predicted_page == target_page, event_time=event_time,
                            page_probabilities=probabilities.tolist())
                rows['soft'].append({**info, **score(decoder, tokenizer, question, WORDS[value], soft_controls, 8)})
                decoder.attach_page_router(None)
                top_controls = dict(controls, memory_slots=torch.full_like(controls['memory_slots'], predicted_page))
                for condition, memory in (('top_one', top_controls), ('correct_page', controls), ('memory_off', {})):
                    rows[condition].append({**info, **score(decoder, tokenizer, question, WORDS[value], memory, 8)})
                if latest_correction_only:
                    selection = select_latest_revision(organism, state, key, 'before')
                    selected_time = selection.get('event_time')
                    resolved = dict(info, selection=selection, event_correct=selected_time == event_time)
                    if selected_time is not None:
                        memory = _memory_args(organism, state, {'key': key, 'intent': 'past', 'event_time': selected_time})
                        resolved.update(score(decoder, tokenizer, question, WORDS[value], memory, 8))
                    else:
                        resolved.update(question=question, exact_tokens=False)
                    rows['resolved_revision'].append(resolved)
            print(f'World {world + 1}, key {key} scored', flush=True)
    summary = {condition: summarize(items) for condition, items in rows.items()}
    summary['native_recall'] = sum(observed)
    summary['route_correct'] = sum(row['route_correct'] for row in rows['soft'])
    if latest_correction_only:
        summary['revision_event_correct'] = sum(row['event_correct'] for row in rows['resolved_revision'])
    if not all(a['tokens'] == b['tokens'] for a, b in
               zip(rows['memory_off'][:len(observed)//2], rows['memory_off'][len(observed)//2:], strict=True)):
        raise ValueError('Memory-off generation changed across otherwise identical prompts')
    write(output, {
        'format': 'spora-awake-temporal-counterfactual-v1',
        'source_sha256': sha(SOURCE), 'base_sha256': sha(MODEL / 'model.safetensors'),
        'reader_sha256': reader_digest, 'router_sha256': router_digest,
        'latest_correction_only': latest_correction_only,
        'summary': summary, 'rows': rows,
        'seconds': time.perf_counter() - started,
        'limits': ['Synthetic histories, one relation, three entity keys, supplied key and bank-local address.',
                   'Top-one uses a separate scoring forward, and this audit does not compare latency.'],
    })
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reader', type=Path, required=True)
    parser.add_argument('--router', type=Path, required=True)
    parser.add_argument('--latest-correction-only', action='store_true')
    args = parser.parse_args()
    main(args.output, args.reader, args.router, args.latest_correction_only)
