"""Measure whether stronger memory vocabulary bias fixes temporal answers."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_awake_temporal_router_output_adapter_20261121 as probe
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from spora.memory_output import MemoryOutputAdapter
from spora.research_temporal_page_router import TemporalPageRouter
from train_awake_fused_state_reader_20261121 import configure_fused_state


@torch.inference_mode()
def generate(decoder, tokenizer, prompt, controls, evidence, adapter, gain):
    decoder.output_adapter = adapter
    memory = probe.without_slot(controls)
    memory['use_cache'] = False
    ids = decoder.generate(
        input_ids=torch.tensor([prompt], device='cuda'),
        attention_mask=torch.ones((1, len(prompt)), dtype=torch.long, device='cuda'),
        max_new_tokens=8, do_sample=False,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        memory_output_logits=evidence, memory_output_gain=gain, **memory,
    )
    tokens = ids[0, len(prompt):].tolist()
    return tokenizer.decode(tokens, skip_special_tokens=True).strip()


def main(output: Path, reader: Path, router_dir: Path, adapter_dir: Path, gains):
    if output.exists():
        raise FileExistsError(output)
    router_dir = router_dir.resolve()
    adapter_dir = adapter_dir.resolve()
    router_report = read(router_dir / 'result.json')
    router_path = router_dir / 'router.pt'
    if router_report.get('router_sha256') != sha(router_path):
        raise ValueError('Router digest mismatch')
    adapter_report = read(adapter_dir / 'result.json')
    adapter_path = adapter_dir / 'adapter.pt'
    if adapter_report.get('adapter_sha256') != sha(adapter_path):
        raise ValueError('Adapter digest mismatch')
    reader_report = read(reader.parent / 'result.json')
    if reader_report.get('reader_sha256') != sha(reader):
        raise ValueError('Reader digest mismatch')
    decoder, tokenizer, originals, _, organism, _ = probe.load_layer_pair()
    configure_fused_state(decoder, originals, reader_report['fraction'])
    decoder.reader.load_state_dict(torch.load(reader, map_location='cpu', weights_only=True)['state'], strict=True)
    router_payload = torch.load(router_path, map_location='cpu', weights_only=True)
    config = router_payload['config']
    router = TemporalPageRouter(config['hidden_width'], config['max_pages'], config['bottleneck']).to('cuda').eval()
    router.load_state_dict(router_payload['state'], strict=True)
    decoder.attach_page_router(router)
    adapter_payload = torch.load(adapter_path, map_location='cpu', weights_only=True)
    if adapter_payload.get('base_sha256') != sha(MODEL / 'model.safetensors'):
        raise ValueError('Adapter base mismatch')
    candidate = MemoryOutputAdapter(**adapter_payload['config']).to('cuda').eval()
    candidate.load_state_dict(adapter_payload['state'], strict=True)
    state, events = probe.build_state(organism)
    rows = []
    for question, controls, target_page, target_time, expected_value, key in probe.rows_for(
            organism, state, events, probe.NAMES[2:], probe.KEYS[2:]):
        prompt, predicted_page, confidence = probe.route_page(decoder, tokenizer, controls, question)
        predicted_time = 0 if predicted_page == 0 else (predicted_page - 1) * probe.TIME_COUNT + list(probe.KEYS).index(key)
        memory, native_value = probe.evidence(organism, state, key, predicted_page, predicted_time)
        row = {'question': question, 'target_page': target_page, 'predicted_page': predicted_page,
               'route_correct': predicted_page == target_page, 'target_value': probe.WORDS[expected_value],
               'native_value': probe.WORDS[native_value], 'native_correct': native_value == expected_value,
               'route_confidence': confidence, 'answers': {}}
        for gain in gains:
            answer = generate(decoder, tokenizer, prompt, controls, memory, candidate, gain)
            row['answers'][str(gain)] = {'answer': answer,
                                         'contains_expected': probe.WORDS[expected_value] in answer,
                                         'exact': answer.rstrip('。.!！ ') == probe.WORDS[expected_value]}
        rows.append(row)
    result = {
        'format': 'spora-awake-temporal-output-gain-audit-v1',
        'source_sha256': sha(SOURCE), 'base_sha256': sha(MODEL / 'model.safetensors'),
        'reader_sha256': sha(reader), 'router_sha256': sha(router_path),
        'adapter_sha256': sha(adapter_path), 'gains': gains, 'rows': len(rows),
        'route_correct': sum(row['route_correct'] for row in rows),
        'native_correct': sum(row['native_correct'] for row in rows),
        'summary': {str(gain): {
            'contains_expected': sum(row['answers'][str(gain)]['contains_expected'] for row in rows),
            'exact': sum(row['answers'][str(gain)]['exact'] for row in rows),
        } for gain in gains},
        'rows_detail': rows,
        'limitations': [
            'Two held identities and one bounded five-page synthetic timeline.',
            'Gain sweep does not train a new adapter and cannot establish general language quality.',
            'Entity address and page-selected value query are supplied by the experiment.',
        ],
    }
    write(output, result)
    print({'rows': len(rows), 'route_correct': result['route_correct'],
           'native_correct': result['native_correct'], 'summary': result['summary']}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reader', type=Path, default=Path('runs/awake-fused-state-reader-v2/reader.pt'))
    parser.add_argument('--router', type=Path, default=Path('runs/awake-temporal-page-router-v2'))
    parser.add_argument('--adapter', type=Path, default=Path('runs/deepseek-spora-memory-output-adapter-v2-20261111'))
    parser.add_argument('--gains', type=float, nargs='+', default=(1., 2., 4., 8.))
    args = parser.parse_args()
    if any(gain <= 0 for gain in args.gains):
        parser.error('Gains must be positive')
    main(args.output, args.reader, args.router, args.adapter, args.gains)
