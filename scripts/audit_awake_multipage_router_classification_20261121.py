"""Audit multipage route predictions separately from answer generation."""

import argparse
from pathlib import Path

from audit_awake_language_layers import load_layer_pair
from audit_awake_automatic_history_routing_20261121 import without_slot
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from spora.research_page_router import MemoryPageRouter
from spora.research_temporal_page_router import TemporalPageRouter
from train_awake_fused_state_reader_20261121 import configure_fused_state
from train_awake_internal_page_router_multipage_20261121 import (
    HELD_TEMPLATES,
    KEYS,
    NAMES,
    PAGE_COUNT,
    build_state,
    rows_for,
)


@torch.inference_mode()
def main(output: Path, trained: Path, reader: Path):
    if output.exists():
        raise FileExistsError(output)
    trained = trained.resolve()
    trained_dir = trained if trained.is_dir() else trained.parent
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
    router_format = config.get('format')
    router_type = (MemoryPageRouter if router_format == MemoryPageRouter.format
                   else TemporalPageRouter if router_format == TemporalPageRouter.format
                   else None)
    if router_type is None:
        raise ValueError('Unknown page router format')
    expected = {'format': router_format, 'hidden_width': decoder.base.config.hidden_size,
                'max_pages': PAGE_COUNT + 1}
    if router_type is TemporalPageRouter:
        expected['bottleneck'] = config.get('bottleneck')
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError('Unexpected multipage router configuration')
    router = (router_type(config['hidden_width'], config['max_pages'], config['bottleneck'])
              if router_type is TemporalPageRouter
              else router_type(config['hidden_width'], config['max_pages'])).to('cuda').eval()
    router.load_state_dict(router_payload['state'], strict=True)
    decoder.attach_page_router(router)
    decoder._router_tokenizer = lambda question: tokenizer.encode(
        tokenizer.apply_chat_template([dict(role='user', content=question)],
                                      tokenize=False, add_generation_prompt=True)
        + '</think>\n\n', add_special_tokens=False)

    state, events = build_state(organism)
    rows = rows_for(organism, tokenizer, state, events, NAMES[2:], KEYS[2:], HELD_TEMPLATES)
    details = []
    for question, controls, target, label in rows:
        prompt = decoder._router_tokenizer(question)
        memory = without_slot(controls)
        decoder(input_ids=torch.tensor([prompt], device='cuda'), logits_to_keep=1, **memory)
        logits = router.last_logits.detach().float()[0]
        probabilities = logits.softmax(-1)
        prediction = int(logits.argmax())
        details.append({
            'question': question,
            'target_page': label,
            'predicted_page': prediction,
            'correct': prediction == label,
            'target_probability': float(probabilities[label]),
            'predicted_probability': float(probabilities[prediction]),
            'margin': float(probabilities[prediction] - probabilities.sort(descending=True).values[1]),
        })

    confusion = [[0 for _ in range(PAGE_COUNT + 1)] for _ in range(PAGE_COUNT + 1)]
    for row in details:
        confusion[row['target_page']][row['predicted_page']] += 1
    result = {
        'format': 'spora-awake-multipage-router-classification-audit-v1',
        'source_sha256': sha(SOURCE),
        'base_sha256': sha(MODEL / 'model.safetensors'),
        'reader_sha256': sha(reader),
        'router_sha256': sha(router_path),
        'rows': len(details),
        'correct': sum(row['correct'] for row in details),
        'accuracy': sum(row['correct'] for row in details) / len(details),
        'mean_target_probability': sum(row['target_probability'] for row in details) / len(details),
        'confusion_matrix': confusion,
        'details': details,
        'limitations': [
            'Two held identities and one bounded five-page synthetic timeline.',
            'Entity address and write provenance are supplied by the experiment.',
            'This isolates page prediction and does not establish open-domain time understanding.',
        ],
    }
    write(output, result)
    print({key: result[key] for key in ('rows', 'correct', 'accuracy', 'mean_target_probability')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trained', type=Path,
                        default=Path('runs/awake-internal-page-router-multipage-v1'))
    parser.add_argument('--reader', type=Path,
                        default=Path('runs/awake-fused-state-reader-v2/reader.pt'))
    args = parser.parse_args()
    main(args.output, args.trained, args.reader)
