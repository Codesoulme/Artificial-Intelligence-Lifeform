"""Compare learned temporal routing with an oracle page on fixed held-out rows."""

import argparse
import time
from pathlib import Path

from audit_awake_automatic_history_routing_20261121 import (
    prompt_ids,
    score,
    without_slot,
)
from audit_awake_language_layers import load_layer_pair
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from scripts.deepseek_semantic_value_pilot import WORDS
from spora.research_temporal_page_router import TemporalPageRouter
from train_awake_fused_state_reader_20261121 import configure_fused_state
from train_awake_temporal_page_router_20261121 import HELD_TEMPLATES, rows_for
from train_awake_internal_page_router_multipage_20261121 import (
    KEYS,
    NAMES,
    build_state,
)


class FixedPageRouter(torch.nn.Module):
    """Return the oracle page as a one-hot page distribution."""

    expects_sequence = True

    def __init__(self, page):
        super().__init__()
        self.page = page

    def forward(self, hidden, page_count=None):
        if page_count is None:
            page_count = 6
        if self.page >= page_count:
            raise ValueError('Oracle page is outside available memory')
        weights = torch.zeros((hidden.shape[0], page_count), device=hidden.device,
                              dtype=torch.float32)
        weights[:, self.page] = 1.
        return weights


def summarize(rows):
    return {
        'rows': len(rows),
        'exact_tokens': sum(row['exact_tokens'] for row in rows),
        'contains_expected': sum(row['contains_expected'] for row in rows),
        'natural_end': sum(row['eos'] for row in rows),
        'mean_first_token_rank': sum(row['first_token_rank'] for row in rows) / len(rows),
    }


@torch.inference_mode()
def run_condition(decoder, tokenizer, rows, router_mode):
    details = []
    for question, controls, _, page, expected_value, _, _ in rows:
        memory = without_slot(controls)
        if router_mode == 'oracle':
            decoder.attach_page_router(FixedPageRouter(page))
        else:
            router = decoder.page_router
            decoder.attach_page_router(router)

        prompt = prompt_ids(tokenizer, question)
        if router_mode == 'learned':
            decoder(input_ids=torch.tensor([prompt], device='cuda'), logits_to_keep=1,
                    **memory)
            logits = decoder.page_router.last_logits.detach().float()[0]
            probabilities = logits.softmax(-1)
            predicted_page = int(logits.argmax())
            target_probability = float(probabilities[page])
        else:
            predicted_page = page
            target_probability = 1.

        result = score(decoder, tokenizer, question,
                       WORDS[expected_value], memory, 8)
        result.update({
            'target_page': page,
            'predicted_page': predicted_page,
            'route_correct': predicted_page == page,
            'target_page_probability': target_probability,
        })
        details.append(result)
    return details


@torch.inference_mode()
def main(output: Path, trained: Path, reader: Path):
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    trained_dir = trained.resolve()
    trained_report = read(trained_dir / 'result.json')
    router_path = trained_dir / 'router.pt'
    if trained_report.get('router_sha256') != sha(router_path):
        raise ValueError('Router digest does not match training report')
    reader_report = read(reader.parent / 'result.json')
    if reader_report.get('reader_sha256') != sha(reader):
        raise ValueError('Reader digest does not match its report')

    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    configure_fused_state(decoder, originals, reader_report['fraction'])
    reader_payload = torch.load(reader, map_location='cpu', weights_only=True)
    decoder.reader.load_state_dict(reader_payload['state'], strict=True)
    router_payload = torch.load(router_path, map_location='cpu', weights_only=True)
    config = router_payload['config']
    if config.get('format') != TemporalPageRouter.format:
        raise ValueError('Expected a temporal page router')
    router = TemporalPageRouter(config['hidden_width'], config['max_pages'],
                                config['bottleneck']).to('cuda').eval()
    router.load_state_dict(router_payload['state'], strict=True)
    decoder.attach_page_router(router)

    state, events = build_state(organism, offset=1)
    rows = rows_for(organism, tokenizer, state, events, NAMES[3:], KEYS[3:], HELD_TEMPLATES)
    learned = run_condition(decoder, tokenizer, rows, 'learned')
    oracle = run_condition(decoder, tokenizer, rows, 'oracle')
    decoder.attach_page_router(None)

    result = {
        'format': 'spora-awake-temporal-router-oracle-readout-v1',
        'source_sha256': sha(SOURCE),
        'base_sha256': sha(MODEL / 'model.safetensors'),
        'reader_sha256': sha(reader),
        'router_sha256': sha(router_path),
        'learned_route': summarize(learned),
        'oracle_page': summarize(oracle),
        'learned_rows': learned,
        'oracle_rows': oracle,
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
        'limitations': [
            'One held identity, one held memory key and one bounded synthetic timeline.',
            'The oracle supplies the correct page and therefore is an upper-bound diagnostic.',
            'This does not establish open-domain memory or conversational ability.',
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    write(output / 'result.json', result)
    print({'learned_route': result['learned_route'],
           'oracle_page': result['oracle_page']}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trained', type=Path,
                        default=Path('runs/awake-temporal-page-router-v2'))
    parser.add_argument('--reader', type=Path,
                        default=Path('runs/awake-fused-state-reader-v2/reader.pt'))
    args = parser.parse_args()
    main(args.output, args.trained, args.reader)
