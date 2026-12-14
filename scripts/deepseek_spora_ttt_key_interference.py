"""Measure fast-weight key similarity and sequential write interference."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]
import torch
from torch.nn import functional as F
from scripts import deepseek_local_baseline as base
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_ttt_joint_writer_reader_pilot import fact_cache
from scripts.deepseek_spora_ttt_persistence_interference import EVENTS, OUT as PERSIST, SOURCE
from spora.research_ttt_ntp import attach_read_adapters, fresh_memory, install, sequential_ntp_write

OUT = ROOT / 'runs/deepseek-spora-ttt-key-interference-20261116.json'


def diagnostics(memory, caches):
    result = {}
    for layer, weight in memory.items():
        reads = []
        for cache in caches:
            key, target = cache['keys'][layer][0], cache['targets'][layer][0]
            prediction = F.linear(key.unsqueeze(0), weight)[0]
            reads.append({'relative_target_error': float((prediction - target).norm() / target.norm().clamp_min(1e-12)),
                          'read_norm': float(prediction.norm()), 'target_norm': float(target.norm())})
        result[str(layer)] = reads
    return result


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'adapter': SOURCE / 'adapters.pt',
             'source_report': SOURCE / 'result.json', 'prior_report': PERSIST / 'result.json',
             'saved_state': PERSIST / 'fast-weights.pt'}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    source_report = json.loads(paths['source_report'].read_text(encoding='utf-8'))
    prior = json.loads(paths['prior_report'].read_text(encoding='utf-8'))
    adapter = torch.load(paths['adapter'], map_location='cpu', weights_only=True)
    if (hashes['base'] != base.WEIGHT_SHA or hashes['adapter'] != source_report['adapter_sha256']
            or hashes['saved_state'] != prior['state_sha256'] or adapter['base_sha256'] != hashes['base']):
        raise ValueError('Source digest mismatch')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed().eval()
    wrappers = install(model, tuple(adapter['layers']))
    readers = attach_read_adapters(wrappers, rank=adapter['rank'])
    for layer, reader in readers.items():
        reader.load_state_dict(adapter['adapters'][str(layer)], strict=True)
    model.requires_grad_(False)
    caches = [fact_cache(model, tokenizer, wrappers, f'{name}喜欢喝{value}。', value) for name, value in EVENTS]
    if any(cache['keys'][layer].shape[0] != 1 for cache in caches for layer in wrappers):
        raise ValueError('This comparison requires single-token values')
    key_geometry = {}
    for layer in wrappers:
        keys = torch.stack([cache['keys'][layer][0] for cache in caches]).float()
        normalized = F.normalize(keys, dim=-1)
        key_geometry[str(layer)] = {'cosine_matrix': (normalized @ normalized.T).cpu().tolist(),
                                    'singular_values': torch.linalg.svdvals(normalized).cpu().tolist(),
                                    'key_norms': keys.norm(dim=-1).cpu().tolist()}
    memory = fresh_memory(wrappers)
    stages = [{'stage': 'empty', 'reads': diagnostics(memory, caches)}]
    for index, cache in enumerate(caches):
        sequential_ntp_write(memory, cache['keys'], cache['targets'], eta=adapter['eta'], ridge=adapter['ridge'])
        stages.append({'stage': f'write_{index + 1}', 'reads': diagnostics(memory, caches)})
    saved = torch.load(paths['saved_state'], map_location='cpu', weights_only=True)
    comparison = {}
    for layer, weight in memory.items():
        previous = saved['weights'][str(layer)].to(weight.device)
        difference = weight - previous
        comparison[str(layer)] = {'exact': bool(torch.equal(weight, previous)),
                                  'max_abs': float(difference.abs().max()),
                                  'relative_norm': float(difference.norm() / previous.norm().clamp_min(1e-12))}
        del previous, difference
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    result = {'events': [{'name': name, 'value': value} for name, value in EVENTS],
              'key_geometry': key_geometry, 'stages': stages, 'saved_state_comparison': comparison,
              'source_sha256': hashes, 'seconds': time.perf_counter() - started,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Three artificial single-token facts and explicitly selected value boundaries.',
                              'Keys and targets captured without prior fast memory active.',
                              'Read errors are measured at write keys, not at decoder query states.',
                              'Key similarity indicates possible interference but does not prove the language-output cause.',
                              'No autonomous write, identity routing, unknown rejection or long-term retention test.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'key_geometry': key_geometry, 'stages': stages, 'saved_state_comparison': comparison}), flush=True)


if __name__ == '__main__':
    main()
