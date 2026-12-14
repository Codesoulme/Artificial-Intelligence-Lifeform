"""Evaluate a fitted query-key bridge in the fast-weight read path."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]
import torch
from scripts import deepseek_local_baseline as base
from scripts import deepseek_spora_ttt_read_adapter_pilot as pilot
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_ttt_joint_writer_reader_pilot import fact_cache
from scripts.deepseek_spora_ttt_persistence_interference import SOURCE
BRIDGE = ROOT / 'runs/deepseek-spora-ttt-query-key-alignment-20261116.bin'
BRIDGE_META = ROOT / 'runs/deepseek-spora-ttt-query-key-alignment-20261116.json.meta'
from spora.research_ttt_ntp import (attach_query_bridges, attach_read_adapters, fresh_memory, install,
                                    sequential_ntp_write, use_memory)

OUT = ROOT / 'runs/deepseek-spora-ttt-query-bridge-read-20261116.json'
TRAIN = (('小林', '酸奶'), ('阿宁', '豆浆'), ('小雨', '咖啡'), ('阿哲', '果汁'))
HELD = (('小赵', '豆浆'), ('小郑', '咖啡'), ('小王', '酸奶'), ('小孙', '果汁'))
UNKNOWN = ('小雪', '阿松')


def exact(answer, value):
    return value is not None and answer.strip().rstrip('。.!！ ').strip() == value


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    start = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'adapter': SOURCE / 'adapters.pt',
             'source_report': SOURCE / 'result.json', 'alignment': BRIDGE, 'alignment_meta': BRIDGE_META}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    source_report = json.loads(paths['source_report'].read_text(encoding='utf-8'))
    alignment_report = json.loads(BRIDGE_META.read_text(encoding='utf-8'))
    adapter = torch.load(paths['adapter'], map_location='cpu', weights_only=True)
    if (hashes['base'] != base.WEIGHT_SHA or hashes['adapter'] != source_report['adapter_sha256']
            or adapter['base_sha256'] != hashes['base'] or alignment_report['sha256'] != hashes['alignment']):
        raise ValueError('Source provenance mismatch')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed().eval()
    wrappers = install(model, tuple(adapter['layers']))
    readers = attach_read_adapters(wrappers, rank=adapter['rank'])
    for layer, reader in readers.items():
        reader.load_state_dict(adapter['adapters'][str(layer)], strict=True)
    model.requires_grad_(False)
    raw = torch.frombuffer(bytearray(BRIDGE.read_bytes()[20:]), dtype=torch.float32).clone()
    bridge_weights = {6: raw[:2048 * 2048].reshape(2048, 2048).T.contiguous(),
                      12: raw[2048 * 2048:].reshape(2048, 2048).T.contiguous()}
    caches = {}
    for name, value in TRAIN + HELD:
        caches[(name, value)] = fact_cache(model, tokenizer, wrappers, f'{name}喜欢喝{value}。', value)
    if any(cache['keys'][layer].shape[0] != 1 for cache in caches.values() for layer in wrappers):
        raise ValueError('Expected one-token values for this probe')

    def make_memory(name, value):
        memory = fresh_memory(wrappers)
        cache = caches[(name, value)]
        return sequential_ntp_write(memory, cache['keys'], cache['targets'], eta=adapter['eta'], ridge=adapter['ridge'])

    def evaluate(name, value, bridge):
        memory = make_memory(name, value)
        if bridge:
            attach_query_bridges(wrappers, bridge_weights)
        else:
            for wrapper in wrappers.values():
                wrapper.query_bridge = None
        question = f'请只回答{name}喜欢喝什么饮料。'
        with torch.inference_mode():
            result = pilot.generate(model, tokenizer, question, memory)
        return {'answer': result['answer'], 'token_ids': result['token_ids'], 'exact': exact(result['answer'], value)}

    rows = []
    for split, cases in (('train', TRAIN), ('held', HELD)):
        for name, value in cases:
            baseline = evaluate(name, value, False)
            bridged = evaluate(name, value, True)
            rows.append({'split': split, 'name': name, 'value': value,
                         'baseline': baseline, 'bridged': bridged})
            print(json.dumps({'split': split, 'name': name, 'baseline': baseline['answer'],
                              'bridged': bridged['answer']}, ensure_ascii=False), flush=True)
    unknown_rows = []
    for name in UNKNOWN:
        memory = fresh_memory(wrappers)
        attach_query_bridges(wrappers, bridge_weights)
        question = f'请只回答{name}喜欢喝什么饮料。'
        result = pilot.generate(model, tokenizer, question, memory)
        unknown_rows.append({'name': name, 'answer': result['answer'], 'token_ids': result['token_ids']})
    summary = {}
    for split in ('train', 'held'):
        subset = [row for row in rows if row['split'] == split]
        summary[split] = {'cases': len(subset), 'baseline_exact': sum(row['baseline']['exact'] for row in subset),
                          'bridged_exact': sum(row['bridged']['exact'] for row in subset),
                          'changed': sum(row['baseline']['token_ids'] != row['bridged']['token_ids'] for row in subset)}
    summary['unknown'] = {'cases': len(unknown_rows), 'nonempty_answers': sum(bool(row['answer']) for row in unknown_rows)}
    if any(base.sha(path) != hashes[key] for path, key in [(paths['base'], 'base'), (paths['adapter'], 'adapter'),
                                                            (paths['source_report'], 'source_report'), (paths['alignment'], 'alignment'),
                                                            (paths['alignment_meta'], 'alignment_meta')]):
        raise ValueError('Protected input changed')
    result = {'summary': summary, 'rows': rows, 'unknown_rows': unknown_rows,
              'source_sha256': hashes, 'bridge_layers': sorted(bridge_weights),
              'seconds': time.perf_counter() - start, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Four training and four held synthetic people, with oracle fact boundaries.',
                              'Bridge fitted from four people and evaluated on four held people.',
                              'Unknown evaluation has an empty fast state but no learned abstention gate.',
                              'Bridge is applied only to the fast delta path; no online bridge learning or persistence.',
                              'No natural routing, corrections, crash recovery or open-domain dialogue.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
