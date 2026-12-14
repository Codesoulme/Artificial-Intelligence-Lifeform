"""Probe orthogonalized fast-weight writes with oracle entity labels.

This tests write-key interference, not autonomous identity resolution.
"""
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]
import torch
from torch.nn import functional as F
from scripts import deepseek_local_baseline as base
from scripts import deepseek_spora_ttt_read_adapter_pilot as pilot
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_ttt_joint_writer_reader_pilot import fact_cache
from scripts.deepseek_spora_ttt_key_interference import diagnostics
from scripts.deepseek_spora_ttt_persistence_interference import EVENTS, OUT as PERSIST, QUESTIONS, SOURCE, exact
from spora.research_ttt_ntp import attach_read_adapters, fresh_memory, install

OUT = ROOT / 'runs/deepseek-spora-ttt-protected-write-probe-20261116.json'


@torch.no_grad()
def protected_write(weight, key, target, protected_keys, *, eta, ridge, min_ratio=1e-4):
    """Update at key while leaving all independent protected keys unchanged."""
    if (weight.ndim != 2 or key.ndim != 1 or target.ndim != 1 or weight.shape != (len(target), len(key))
            or not 0 < eta <= 1 or ridge <= 0 or not 0 < min_ratio < 1
            or any(item.ndim != 1 or item.shape != key.shape for item in protected_keys)
            or not all(bool(torch.isfinite(item).all()) for item in (weight, key, target, *protected_keys))):
        raise ValueError('Invalid protected write inputs')
    if float(key.norm()) == 0 or any(float(item.norm()) == 0 for item in protected_keys):
        raise ValueError('Write and protected keys must be nonzero')
    projected = key.float()
    rank = 0
    if protected_keys:
        matrix = torch.stack([F.normalize(item.float(), dim=0) for item in protected_keys], dim=1)
        basis, singular, _ = torch.linalg.svd(matrix, full_matrices=False)
        rank = int((singular > singular.max() * 1e-6).sum())
        basis = basis[:, :rank]
        projected = projected - basis @ (basis.T @ projected)
    ratio = float(projected.norm() / key.norm())
    if not math.isfinite(ratio) or ratio < min_ratio:
        raise ValueError('Insufficient independent key component')
    residual = target.float() - F.linear(key.float().unsqueeze(0), weight.float())[0]
    denominator = torch.dot(key.float(), projected) + ridge
    if not bool(torch.isfinite(denominator)) or float(denominator) <= 0:
        raise ValueError('Invalid projected write denominator')
    update = eta * residual.unsqueeze(1) * projected.unsqueeze(0) / denominator
    if not bool(torch.isfinite(update).all()):
        raise ValueError('Nonfinite protected update')
    weight.add_(update.to(weight.dtype))
    return {'projected_fraction': ratio, 'protected_rank': rank, 'update_norm': float(update.norm())}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'adapter': SOURCE / 'adapters.pt',
             'source_report': SOURCE / 'result.json', 'baseline': PERSIST / 'result.json'}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    source_report = json.loads(paths['source_report'].read_text(encoding='utf-8'))
    baseline = json.loads(paths['baseline'].read_text(encoding='utf-8'))
    adapter = torch.load(paths['adapter'], map_location='cpu', weights_only=True)
    if (hashes['base'] != base.WEIGHT_SHA or hashes['adapter'] != source_report['adapter_sha256']
            or adapter['base_sha256'] != hashes['base']
            or baseline['source_sha256']['adapter'] != hashes['adapter']):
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
        raise ValueError('This probe requires one token per value')
    memory = fresh_memory(wrappers)
    known = {layer: {} for layer in wrappers}
    stages = []
    expected = {}
    for index, ((name, value), cache) in enumerate(zip(EVENTS, caches)):
        metadata = {}
        # Entity labels are supplied by the experiment, not inferred from text.
        for layer, weight in memory.items():
            key, target = cache['keys'][layer][0], cache['targets'][layer][0]
            protected = [other_key for other_name, other_key in known[layer].items() if other_name != name]
            before = [F.linear(other_key.unsqueeze(0), weight)[0].clone() for other_key in protected]
            metadata[str(layer)] = protected_write(weight, key, target, protected, eta=adapter['eta'], ridge=adapter['ridge'])
            after = [F.linear(other_key.unsqueeze(0), weight)[0] for other_key in protected]
            metadata[str(layer)]['protected_read_max_error'] = max(
                (float((a - b).abs().max()) for a, b in zip(after, before)), default=0.)
            known[layer][name] = key.detach().clone()
        expected[name] = value
        rows = []
        for person, question in QUESTIONS:
            answer = pilot.generate(model, tokenizer, question, memory)
            rows.append({'name': person, 'answer': answer['answer'], 'token_ids': answer['token_ids'],
                         'expected': expected.get(person), 'exact': exact(answer['answer'], expected.get(person))})
        stages.append({'stage': f'write_{index + 1}', 'metadata': metadata,
                       'read_at_write_keys': diagnostics(memory, caches), 'rows': rows})
        print(json.dumps({'stage': index + 1, 'answers': [row['answer'] for row in rows]}, ensure_ascii=True), flush=True)
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    result = {'stages': stages, 'baseline_stages': baseline['stages'], 'source_sha256': hashes,
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Three authored facts, one corrected person and one unknown-person query.',
                              'Entity identity and value boundaries supplied by experiment; not autonomous routing.',
                              'Protected vectors and record grouping are separate auxiliary state, not base weights.',
                              'Protection at write keys does not guarantee protection at decoder query states.',
                              'Adapter was not trained on protected-write states; no persistence or crash recovery tested.',
                              'No confidentiality, unknown rejection, natural dialogue or general memory claim.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'stages': [{'stage': stage['stage'], 'answers': [row['answer'] for row in stage['rows']],
                                  'metadata': stage['metadata']} for stage in stages]}, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
