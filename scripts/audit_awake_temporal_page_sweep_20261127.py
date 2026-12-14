"""Sweep each temporal page to localize deep-page readout failures."""

import argparse
import time
from pathlib import Path

from audit_awake_automatic_history_routing_20261121 import prompt_ids, without_slot
from audit_awake_language_layers import load_layer_pair
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from scripts.deepseek_semantic_value_pilot import WORDS
from spora.research_temporal_page_router import TemporalPageRouter
from train_awake_fused_state_reader_20261121 import configure_fused_state
from train_awake_temporal_page_router_20261121 import HELD_TEMPLATES, rows_for
from train_awake_internal_page_router_multipage_20261121 import KEYS, NAMES
from train_awake_temporal_oracle_reader_20261127 import (
    HELD_OFFSET,
    FixedPageRouter,
    build_offset_state,
)
from train_awake_dialogue_recovery import memory_logits


@torch.inference_mode()
def main(output: Path, reader: Path):
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    reader = reader.resolve()
    reader_report = read(reader.parent / 'result.json')
    if reader_report.get('reader_sha256') != sha(reader):
        raise ValueError('Reader digest mismatch')
    payload = torch.load(reader, map_location='cpu', weights_only=True)
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    configure_fused_state(decoder, originals, payload.get('fraction', .05))
    decoder.reader.load_state_dict(payload['state'], strict=True)

    state, events = build_offset_state(organism, HELD_OFFSET)
    rows = rows_for(organism, tokenizer, state, events, NAMES[3:], KEYS[3:], HELD_TEMPLATES)
    details = []
    for question, controls, _, target_page, expected_value, _, _ in rows:
        target = tokenizer.encode(WORDS[expected_value], add_special_tokens=False)
        prompt = prompt_ids(tokenizer, question)
        pages = []
        for page in range(6):
            decoder.attach_page_router(FixedPageRouter(page))
            logits = memory_logits(decoder, prompt, target, without_slot(controls))
            first = logits[0]
            token = target[0]
            rank = int((first > first[token]).sum().item()) + 1
            pages.append({
                'page': page,
                'first_token_rank': rank,
                'target_log_probability': float(first.log_softmax(-1)[token]),
            })
        best = min(pages, key=lambda item: item['first_token_rank'])
        details.append({
            'question': question,
            'expected': WORDS[expected_value],
            'target_page': target_page,
            'best_page': best['page'],
            'target_page_rank': pages[target_page]['first_token_rank'],
            'pages': pages,
        })
    decoder.attach_page_router(None)
    result = {
        'format': 'spora-temporal-page-sweep-v1',
        'source_sha256': sha(SOURCE),
        'base_sha256': sha(MODEL / 'model.safetensors'),
        'reader_sha256': sha(reader),
        'held_offset': HELD_OFFSET,
        'rows': details,
        'target_page_is_best': sum(row['target_page'] == row['best_page'] for row in details),
        'mean_target_page_rank': sum(row['target_page_rank'] for row in details) / len(details),
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
        'limitations': [
            'One held identity, one held memory key and one synthetic timeline offset.',
            'First-token rank is a diagnostic and not a complete answer metric.',
            'This does not establish open-domain memory or conversational ability.',
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output, result)
    print({key: result[key] for key in ('target_page_is_best', 'mean_target_page_rank')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reader', type=Path, required=True)
    args = parser.parse_args()
    main(args.output, args.reader)
