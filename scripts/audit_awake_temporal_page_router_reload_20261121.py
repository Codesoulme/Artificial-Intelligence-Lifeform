"""Reload a temporal page router and audit ordinary parity plus page choice."""

import argparse
from pathlib import Path

from audit_awake_language_layers import load_layer_pair
from audit_awake_ordinary_generation import QUESTIONS
from audit_awake_automatic_history_routing_20261121 import without_slot
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from spora.research_temporal_page_router import TemporalPageRouter
from train_awake_fused_state_reader_20261121 import configure_fused_state
from train_awake_internal_page_router_multipage_20261121 import (
    HELD_TEMPLATES,
    KEYS,
    NAMES,
    build_state,
    rows_for,
)


@torch.inference_mode()
def ordinary(decoder, tokenizer):
    rows = []
    for question in QUESTIONS[:3]:
        rendered = tokenizer.apply_chat_template(
            [dict(role='user', content=question)], tokenize=False,
            add_generation_prompt=True,
        ) + '</think>\n\n'
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        generated = decoder.generate(
            input_ids=torch.tensor([ids], device='cuda'),
            attention_mask=torch.ones((1, len(ids)), dtype=torch.long, device='cuda'),
            max_new_tokens=32, do_sample=False, use_cache=True,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
        tail = generated[0, len(ids):].tolist()
        rows.append({'question': question, 'tokens': tail,
                     'answer': tokenizer.decode(tail, skip_special_tokens=True).strip()})
    return rows


@torch.inference_mode()
def route_rows(decoder, tokenizer, organism, names, keys):
    state, events = build_state(organism)
    rows = rows_for(organism, tokenizer, state, events, names, keys, HELD_TEMPLATES)
    details = []
    for question, controls, _, page in rows:
        decoder(input_ids=torch.tensor([tokenizer.encode(
            tokenizer.apply_chat_template([dict(role='user', content=question)],
                                           tokenize=False, add_generation_prompt=True)
            + '</think>\n\n', add_special_tokens=False)], device='cuda'),
                logits_to_keep=1, **without_slot(controls))
        logits = decoder.page_router.last_logits.detach().float()[0]
        probabilities = logits.softmax(-1)
        prediction = int(logits.argmax())
        details.append({'question': question, 'target_page': page,
                        'predicted_page': prediction, 'correct': prediction == page,
                        'target_probability': float(probabilities[page])})
    return details


def main(output: Path, trained: Path, reader: Path):
    if output.exists():
        raise FileExistsError(output)
    trained = trained.resolve()
    trained_dir = trained if trained.is_dir() else trained.parent
    report = read(trained_dir / 'result.json')
    router_path = trained_dir / 'router.pt'
    if report.get('router_sha256') != sha(router_path):
        raise ValueError('Router digest mismatch')
    reader_report = read(reader.parent / 'result.json')
    if reader_report.get('reader_sha256') != sha(reader):
        raise ValueError('Reader digest mismatch')

    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    configure_fused_state(decoder, originals, reader_report['fraction'])
    reader_payload = torch.load(reader, map_location='cpu', weights_only=True)
    decoder.reader.load_state_dict(reader_payload['state'], strict=True)
    ordinary_before = ordinary(decoder, tokenizer)

    payload = torch.load(router_path, map_location='cpu', weights_only=True)
    config = payload['config']
    if config.get('format') != TemporalPageRouter.format:
        raise ValueError('Expected temporal router')
    router = TemporalPageRouter(config['hidden_width'], config['max_pages'],
                                config['bottleneck']).to('cuda').eval()
    router.load_state_dict(payload['state'], strict=True)
    decoder.attach_page_router(router)
    ordinary_after = ordinary(decoder, tokenizer)
    details = route_rows(decoder, tokenizer, organism, NAMES[2:], KEYS[2:])
    result = {
        'format': 'spora-awake-temporal-page-router-reload-audit-v1',
        'source_sha256': sha(SOURCE),
        'base_sha256': sha(MODEL / 'model.safetensors'),
        'reader_sha256': sha(reader),
        'router_sha256': sha(router_path),
        'ordinary_token_parity': all(a['tokens'] == b['tokens']
                                     for a, b in zip(ordinary_before, ordinary_after, strict=True)),
        'ordinary_before': ordinary_before,
        'ordinary_after': ordinary_after,
        'route_rows': len(details),
        'route_correct': sum(row['correct'] for row in details),
        'route_accuracy': sum(row['correct'] for row in details) / len(details),
        'mean_target_probability': sum(row['target_probability'] for row in details) / len(details),
        'route_details': details,
        'limitations': [
            'Two held identities, one bounded five-page synthetic timeline and authored questions.',
            'Entity address and write provenance are supplied by the experiment.',
            'This proves reload and temporal page selection only, not open-domain memory or chat.',
        ],
    }
    write(output, result)
    print({key: result[key] for key in
           ('ordinary_token_parity', 'route_rows', 'route_correct', 'route_accuracy')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trained', type=Path, required=True)
    parser.add_argument('--reader', type=Path,
                        default=Path('runs/awake-fused-state-reader-v2/reader.pt'))
    args = parser.parse_args()
    main(args.output, args.trained, args.reader)
