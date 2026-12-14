"""Audit a trained temporal reader with the learned temporal page router."""

import argparse
import time
from pathlib import Path

from audit_awake_automatic_history_routing_20261121 import prompt_ids, score, without_slot
from audit_awake_language_layers import load_layer_pair
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from scripts.deepseek_semantic_value_pilot import WORDS
from spora.research_temporal_page_router import TemporalPageRouter
from train_awake_fused_state_reader_20261121 import configure_fused_state
from train_awake_temporal_page_router_20261121 import HELD_TEMPLATES, rows_for
from train_awake_internal_page_router_multipage_20261121 import KEYS, NAMES
from train_awake_temporal_oracle_reader_20261127 import HELD_OFFSET, build_offset_state


def summarize(rows):
    return {
        'rows': len(rows),
        'route_correct': sum(row['route_correct'] for row in rows),
        'route_accuracy': sum(row['route_correct'] for row in rows) / len(rows),
        'exact_tokens': sum(row['exact_tokens'] for row in rows),
        'contains_expected': sum(row['contains_expected'] for row in rows),
        'natural_end': sum(row['eos'] for row in rows),
        'mean_first_token_rank': sum(row['first_token_rank'] for row in rows) / len(rows),
    }


@torch.inference_mode()
def main(output: Path, reader: Path, router_path: Path):
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    reader = reader.resolve()
    router_path = router_path.resolve()
    reader_report = read(reader.parent / 'result.json')
    if reader_report.get('reader_sha256') != sha(reader):
        raise ValueError('Reader digest mismatch')
    router_report = read(router_path.parent / 'result.json')
    if router_report.get('router_sha256') != sha(router_path):
        raise ValueError('Router digest mismatch')

    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    reader_payload = torch.load(reader, map_location='cpu', weights_only=True)
    fraction = reader_payload.get('fraction', reader_report.get('fraction', .05))
    configure_fused_state(decoder, originals, fraction)
    decoder.reader.load_state_dict(reader_payload['state'], strict=True)
    router_payload = torch.load(router_path, map_location='cpu', weights_only=True)
    config = router_payload['config']
    if config.get('format') != TemporalPageRouter.format:
        raise ValueError('Expected a temporal page router')
    router = TemporalPageRouter(config['hidden_width'], config['max_pages'],
                                config['bottleneck']).to('cuda').eval()
    router.load_state_dict(router_payload['state'], strict=True)
    decoder.attach_page_router(router)

    state, events = build_offset_state(organism, HELD_OFFSET)
    rows = rows_for(organism, tokenizer, state, events, NAMES[3:], KEYS[3:], HELD_TEMPLATES)
    details = []
    for question, controls, _, page, expected_value, _, _ in rows:
        memory = without_slot(controls)
        prompt = prompt_ids(tokenizer, question)
        decoder(input_ids=torch.tensor([prompt], device='cuda'), logits_to_keep=1,
                **memory)
        logits = decoder.page_router.last_logits.detach().float()[0]
        probabilities = logits.softmax(-1)
        prediction = int(logits.argmax())
        result = score(decoder, tokenizer, question, WORDS[expected_value], memory, 8)
        result.update({
            'target_page': page,
            'predicted_page': prediction,
            'route_correct': prediction == page,
            'target_page_probability': float(probabilities[page]),
        })
        details.append(result)

    result = {
        'format': 'spora-temporal-oracle-reader-learned-router-audit-v1',
        'source_sha256': sha(SOURCE),
        'base_sha256': sha(MODEL / 'model.safetensors'),
        'reader_sha256': sha(reader),
        'router_sha256': sha(router_path),
        'held_offset': HELD_OFFSET,
        'summary': summarize(details),
        'rows': details,
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
        'limitations': [
            'One held identity, one held memory key and one synthetic timeline offset.',
            'The router was trained separately and the reader uses a research-only candidate.',
            'This does not establish open-domain memory or conversational ability.',
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output, result)
    print(result['summary'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reader', type=Path, required=True)
    parser.add_argument('--router', type=Path,
                        default=Path('runs/awake-temporal-page-router-v2/router.pt'))
    args = parser.parse_args()
    main(args.output, args.reader, args.router)
