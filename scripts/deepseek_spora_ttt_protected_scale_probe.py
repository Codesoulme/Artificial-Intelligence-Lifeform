"""Compare ordinary and protected fast writes over multiple authored people."""
import json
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
from scripts.deepseek_spora_ttt_persistence_interference import SOURCE, exact
from scripts.deepseek_spora_ttt_protected_write_probe import protected_write
from spora.research_ttt_ntp import attach_read_adapters, fresh_memory, install, sequential_ntp_write

OUT = ROOT / 'runs/deepseek-spora-ttt-protected-scale-20261116.json'
EVENTS = (('小林', '酸奶'), ('阿宁', '豆浆'), ('小雨', '咖啡'), ('阿哲', '果汁'),
          ('小赵', '豆浆'), ('小郑', '咖啡'), ('小王', '酸奶'), ('小孙', '果汁'),
          ('小林', '豆浆'), ('小赵', '酸奶'))
NAMES = tuple(dict.fromkeys(name for name, _ in EVENTS))
UNKNOWN = ('小雪', '阿松')
CHECKPOINTS = (2, 4, 8, 10)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'adapter': SOURCE / 'adapters.pt',
             'source_report': SOURCE / 'result.json'}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    source_report = json.loads(paths['source_report'].read_text(encoding='utf-8'))
    adapter = torch.load(paths['adapter'], map_location='cpu', weights_only=True)
    if (hashes['base'] != base.WEIGHT_SHA or hashes['adapter'] != source_report['adapter_sha256']
            or adapter['base_sha256'] != hashes['base']):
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
        raise ValueError('Expected one token per value')
    memories = {kind: fresh_memory(wrappers) for kind in ('ordinary', 'protected')}
    keys = {layer: {} for layer in wrappers}
    current = {}
    stages = []
    for index, ((name, value), cache) in enumerate(zip(EVENTS, caches), start=1):
        timing, protection = {}, {}
        torch.cuda.synchronize()
        start = time.perf_counter()
        sequential_ntp_write(memories['ordinary'], cache['keys'], cache['targets'],
                             eta=adapter['eta'], ridge=adapter['ridge'])
        torch.cuda.synchronize()
        timing['ordinary_write_seconds'] = time.perf_counter() - start
        torch.cuda.synchronize()
        start = time.perf_counter()
        # The test supplies the entity identity for protection and correction.
        for layer, weight in memories['protected'].items():
            key, target = cache['keys'][layer][0], cache['targets'][layer][0]
            other_keys = [item for person, item in keys[layer].items() if person != name]
            before = [F.linear(item.unsqueeze(0), weight)[0].clone() for item in other_keys]
            stats = protected_write(weight, key, target, other_keys, eta=adapter['eta'], ridge=adapter['ridge'])
            after = [F.linear(item.unsqueeze(0), weight)[0] for item in other_keys]
            stats['protected_read_max_error'] = max((float((x - y).abs().max()) for x, y in zip(after, before)), default=0.)
            protection[str(layer)] = stats
            keys[layer][name] = key.detach().clone()
        torch.cuda.synchronize()
        timing['protected_write_seconds_with_diagnostics'] = time.perf_counter() - start
        current[name] = value
        if index not in CHECKPOINTS:
            continue
        rows = []
        for person in NAMES + UNKNOWN:
            question = f'请只回答{person}喜欢喝什么饮料。'
            row = {'name': person, 'expected': current.get(person), 'outputs': {}}
            for kind, memory in memories.items():
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = pilot.generate(model, tokenizer, question, memory)
                torch.cuda.synchronize()
                row['outputs'][kind] = {'answer': result['answer'], 'token_ids': result['token_ids'],
                                        'exact': exact(result['answer'], current.get(person)),
                                        'seconds': time.perf_counter() - start}
            rows.append(row)
        summary = {}
        for kind in memories:
            summary[kind] = {'known': sum(row['expected'] is not None for row in rows),
                             'known_exact': sum(row['outputs'][kind]['exact'] for row in rows),
                             'unrecorded': sum(row['expected'] is None for row in rows),
                             'unrecorded_answered': sum(row['expected'] is None and bool(row['outputs'][kind]['answer']) for row in rows)}
        stages.append({'after_events': index, 'summary': summary, 'rows': rows, 'write_timing': timing,
                       'protection': protection,
                       'protected_key_bytes': sum(item.numel() * item.element_size() for layer in keys.values() for item in layer.values())})
        print(json.dumps({'events': index, 'summary': summary}, ensure_ascii=True), flush=True)
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    result = {'events': [{'name': name, 'value': value} for name, value in EVENTS], 'stages': stages,
              'source_sha256': hashes,
              'fast_weight_bytes_per_method': sum(value.numel() * value.element_size() for value in memories['ordinary'].values()),
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Eight authored people, four repeated training values, two corrections and two fixed unknown names.',
                              'Entity identity, fact boundaries and correction grouping supplied by the experiment.',
                              'Protected key vectors stored separately in memory; no persistent transaction or reload tested.',
                              'Read adapter was trained on isolated facts and was not trained on either sequential update method.',
                              'Every unrecorded nonempty response is counted, including refusals; inspect outputs for semantics.',
                              'Protected write timing includes read-preservation diagnostics; not a fair performance benchmark.',
                              'No natural language routing, calibrated unknown detection, long-term memory or independent test set.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'stages': [{'events': stage['after_events'], 'summary': stage['summary'],
                                  'protection': stage['protection']} for stage in stages],
                      'peak_allocated_bytes': result['peak_allocated_bytes']}), flush=True)


if __name__ == '__main__':
    main()
