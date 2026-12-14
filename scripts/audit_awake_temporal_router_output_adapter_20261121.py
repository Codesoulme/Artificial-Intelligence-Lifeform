"""Audit temporal routing followed by a neural memory-to-vocabulary adapter."""

import argparse
from pathlib import Path

from audit_awake_language_layers import load_layer_pair
from audit_awake_automatic_history_routing_20261121 import without_slot
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from scripts.deepseek_semantic_value_pilot import WORDS
from scripts.deepseek_spora_memory_answer_distill import _memory_args
from spora.growing import query
from spora.memory_output import MemoryOutputAdapter
from spora.research_temporal_page_router import TemporalPageRouter
from train_awake_fused_state_reader_20261121 import configure_fused_state
from train_awake_internal_page_router_multipage_20261121 import (
    HELD_TEMPLATES,
    KEYS,
    NAMES,
    PAGE_COUNT,
    build_state,
)


OUTPUT_SOURCE = Path('runs/deepseek-spora-memory-output-adapter-v2-20261111')
TIME_COUNT = 8


def prompt_ids(tokenizer, question):
    rendered = tokenizer.apply_chat_template(
        [dict(role='user', content=question)], tokenize=False,
        add_generation_prompt=True,
    ) + '</think>\n\n'
    return tokenizer.encode(rendered, add_special_tokens=False)


def rows_for(organism, state, events, names, keys):
    rows = []
    for key, name in zip(keys, names, strict=True):
        for index in range(6):
            page = 0 if index == 0 else index
            event_time = 0 if page == 0 else (page - 1) * TIME_COUNT + list(KEYS).index(key)
            expected_value = events[key, PAGE_COUNT - 1] if page == 0 else events[key, page - 1]
            question = HELD_TEMPLATES[index * 2 + 1].format(name=name)
            controls = _memory_args(organism, state, {
                'key': key,
                'intent': 'current' if page == 0 else 'past',
                'event_time': event_time,
            })
            rows.append((question, controls, page, event_time, expected_value, key))
    return rows


@torch.inference_mode()
def route_page(decoder, tokenizer, controls, question):
    prompt = prompt_ids(tokenizer, question)
    decoder(input_ids=torch.tensor([prompt], device='cuda'), logits_to_keep=1,
            **without_slot(controls))
    logits = decoder.page_router.last_logits.detach().float()[0]
    return prompt, int(logits.argmax()), float(logits.softmax(-1).max())


def evidence(organism, state, key, page, event_time):
    device = next(organism.parameters()).device
    keys = torch.tensor([key], dtype=torch.long, device=device)
    if page == 0:
        modes = torch.zeros_like(keys)
        times = torch.zeros_like(keys)
    else:
        modes = torch.ones_like(keys)
        times = torch.tensor([event_time], dtype=torch.long, device=device)
    values = query(organism, state, keys, modes, times)
    if not bool(torch.isfinite(values).all()):
        raise ValueError('Nonfinite memory evidence')
    return values, int(values.argmax(-1)[0])


@torch.inference_mode()
def generate(decoder, tokenizer, prompt, controls, memory_logits, adapter):
    decoder.output_adapter = adapter
    memory = without_slot(controls)
    memory['use_cache'] = False
    ids = decoder.generate(
        input_ids=torch.tensor([prompt], device='cuda'),
        attention_mask=torch.ones((1, len(prompt)), dtype=torch.long, device='cuda'),
        max_new_tokens=8, do_sample=False,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        **memory, memory_output_logits=memory_logits,
    )
    tokens = ids[0, len(prompt):].tolist()
    return tokens, tokenizer.decode(tokens, skip_special_tokens=True).strip()


def main(output: Path, reader: Path, router_dir: Path, output_dir: Path):
    if output.exists():
        raise FileExistsError(output)
    router_dir = router_dir.resolve()
    output_dir = output_dir.resolve()
    router_report = read(router_dir / 'result.json')
    router_path = router_dir / 'router.pt'
    if router_report.get('router_sha256') != sha(router_path):
        raise ValueError('Router digest mismatch')
    if router_report.get('config', {}).get('format') != TemporalPageRouter.format:
        raise ValueError('Expected temporal router candidate')
    adapter_report = read(output_dir / 'result.json')
    adapter_path = output_dir / 'adapter.pt'
    if adapter_report.get('adapter_sha256') != sha(adapter_path):
        raise ValueError('Output adapter digest mismatch')
    reader_report = read(reader.parent / 'result.json')
    if reader_report.get('reader_sha256') != sha(reader):
        raise ValueError('Reader digest mismatch')

    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    configure_fused_state(decoder, originals, reader_report['fraction'])
    reader_payload = torch.load(reader, map_location='cpu', weights_only=True)
    decoder.reader.load_state_dict(reader_payload['state'], strict=True)
    router_payload = torch.load(router_path, map_location='cpu', weights_only=True)
    config = router_payload['config']
    router = TemporalPageRouter(config['hidden_width'], config['max_pages'], config['bottleneck']).to('cuda').eval()
    router.load_state_dict(router_payload['state'], strict=True)
    decoder.attach_page_router(router)
    adapter_payload = torch.load(adapter_path, map_location='cpu', weights_only=True)
    if adapter_payload.get('base_sha256') != sha(MODEL / 'model.safetensors'):
        raise ValueError('Output adapter base mismatch')
    candidate = MemoryOutputAdapter(**adapter_payload['config']).to('cuda').eval()
    candidate.load_state_dict(adapter_payload['state'], strict=True)
    original = decoder.output_adapter
    state, events = build_state(organism)
    rows = []
    for question, controls, target_page, target_time, expected_value, key in rows_for(
            organism, state, events, NAMES[2:], KEYS[2:]):
        prompt, predicted_page, route_confidence = route_page(decoder, tokenizer, controls, question)
        predicted_time = 0 if predicted_page == 0 else (predicted_page - 1) * TIME_COUNT + list(KEYS).index(key)
        memory_logits, native_value = evidence(organism, state, key, predicted_page, predicted_time)
        outputs = {}
        for label, adapter in (('original', original), ('candidate', candidate)):
            tokens, answer = generate(decoder, tokenizer, prompt, controls, memory_logits, adapter)
            outputs[label] = {
                'answer': answer,
                'tokens': tokens,
                'contains_expected': WORDS[expected_value] in answer,
                'exact': answer.rstrip('。.!！ ') == WORDS[expected_value],
            }
        rows.append({
            'question': question,
            'target_page': target_page,
            'predicted_page': predicted_page,
            'route_correct': predicted_page == target_page,
            'route_confidence': route_confidence,
            'target_value': WORDS[expected_value],
            'native_predicted_value': WORDS[native_value],
            'native_value_correct': native_value == expected_value,
            'outputs': outputs,
        })
    decoder.output_adapter = original
    result = {
        'format': 'spora-awake-temporal-router-output-adapter-audit-v1',
        'source_sha256': sha(SOURCE),
        'base_sha256': sha(MODEL / 'model.safetensors'),
        'reader_sha256': sha(reader),
        'router_sha256': sha(router_path),
        'output_adapter_sha256': sha(adapter_path),
        'rows': len(rows),
        'route_correct': sum(row['route_correct'] for row in rows),
        'native_value_correct': sum(row['native_value_correct'] for row in rows),
        'original_contains_expected': sum(row['outputs']['original']['contains_expected'] for row in rows),
        'candidate_contains_expected': sum(row['outputs']['candidate']['contains_expected'] for row in rows),
        'original_exact': sum(row['outputs']['original']['exact'] for row in rows),
        'candidate_exact': sum(row['outputs']['candidate']['exact'] for row in rows),
        'rows_detail': rows,
        'limitations': [
            'Two held identities and one bounded five-page synthetic timeline.',
            'Entity address is supplied by the experiment; the temporal router selects the page.',
            'The value query is evaluated after the predicted page and is not an open-world memory test.',
            'The output adapter was trained on a finite beverage vocabulary and is not a chat model.',
        ],
    }
    write(output, result)
    print({key: result[key] for key in
           ('rows', 'route_correct', 'native_value_correct', 'original_exact', 'candidate_exact')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reader', type=Path,
                        default=Path('runs/awake-fused-state-reader-v2/reader.pt'))
    parser.add_argument('--router', type=Path,
                        default=Path('runs/awake-temporal-page-router-v2'))
    parser.add_argument('--output-adapter', type=Path, default=OUTPUT_SOURCE)
    args = parser.parse_args()
    main(args.output, args.reader, args.router, args.output_adapter)
