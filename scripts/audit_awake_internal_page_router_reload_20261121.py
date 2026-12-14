"""Reload the internal page router and check ordinary-language parity."""

import argparse
from pathlib import Path

from audit_awake_feedforward_memory import history_cases
from audit_awake_language_layers import load_layer_pair
from audit_awake_ordinary_generation import QUESTIONS
from audit_awake_automatic_history_routing_20261121 import score, without_slot
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from spora.research_page_router import MemoryPageRouter
from train_awake_fused_state_reader_20261121 import configure_fused_state


@torch.inference_mode()
def ordinary(decoder, tokenizer):
    rows = []
    for question in QUESTIONS[:3]:
        prompt = tokenizer.apply_chat_template(
            [dict(role='user', content=question)], tokenize=False,
            add_generation_prompt=True,
        ) + '</think>\n\n'
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        generated = decoder.generate(
            input_ids=torch.tensor([ids], device='cuda'),
            attention_mask=torch.ones((1, len(ids)), dtype=torch.long, device='cuda'),
            max_new_tokens=32,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        tokens = generated[0, len(ids):].tolist()
        rows.append({'question': question, 'tokens': tokens,
                     'answer': tokenizer.decode(tokens, skip_special_tokens=True).strip()})
    return rows


def main(output: Path, trained: Path, reader: Path, router_path: Path):
    if output.exists():
        raise FileExistsError(output)
    report = read(trained.parent / 'result.json')
    if report.get('router_sha256') != sha(router_path):
        raise ValueError('Router digest does not match training report')
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    reader_report = read(reader.parent / 'result.json')
    if reader_report.get('reader_sha256') != sha(reader):
        raise ValueError('Reader digest does not match its report')
    configure_fused_state(decoder, originals, reader_report['fraction'])
    reader_payload = torch.load(reader, map_location='cpu', weights_only=True)
    decoder.reader.load_state_dict(reader_payload['state'], strict=True)
    ordinary_before = ordinary(decoder, tokenizer)

    router_payload = torch.load(router_path, map_location='cpu', weights_only=True)
    config = router_payload.get('config')
    if config != {'format': MemoryPageRouter.format, 'hidden_width': decoder.base.config.hidden_size,
                  'max_pages': 2}:
        raise ValueError('Router configuration mismatch')
    router = MemoryPageRouter(config['hidden_width'], config['max_pages']).to('cuda').eval()
    router.load_state_dict(router_payload['state'], strict=True)
    decoder.attach_page_router(router)
    ordinary_after = ordinary(decoder, tokenizer)
    _, held = history_cases(organism)
    rows = [score(decoder, tokenizer, question, expected, without_slot(memory), 8)
            for question, expected, memory, _ in held]
    result = {
        'format': 'spora-internal-page-router-reload-audit-v1',
        'source_sha256': sha(SOURCE),
        'base_sha256': sha(MODEL / 'model.safetensors'),
        'reader_sha256': sha(reader),
        'router_sha256': sha(router_path),
        'ordinary_before': ordinary_before,
        'ordinary_after': ordinary_after,
        'ordinary_token_parity': all(a['tokens'] == b['tokens']
                                     for a, b in zip(ordinary_before, ordinary_after, strict=True)),
        'memory_rows': rows,
        'memory_summary': {
            'exact_tokens': sum(row['exact_tokens'] for row in rows),
            'contains_expected': sum(row['contains_expected'] for row in rows),
            'natural_end': sum(row['eos'] for row in rows),
            'rows': len(rows),
        },
    }
    write(output, result)
    print({key: result[key] for key in ('ordinary_token_parity', 'memory_summary')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trained', type=Path, required=True)
    parser.add_argument('--reader', type=Path, required=True)
    parser.add_argument('--router', type=Path, required=True)
    args = parser.parse_args()
    main(args.output, args.trained, args.reader, args.router)
