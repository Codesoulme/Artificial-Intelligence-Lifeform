"""Compare query-time decoder keys against protected and ordinary write keys."""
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
from scripts.deepseek_spora_ttt_persistence_interference import SOURCE
from scripts.deepseek_spora_ttt_protected_scale_probe import EVENTS, NAMES, OUT as SCALE, UNKNOWN
from scripts.deepseek_spora_ttt_protected_write_probe import protected_write
from spora.research_ttt_ntp import attach_read_adapters, fresh_memory, install, sequential_ntp_write, use_memory

OUT = ROOT / 'runs/deepseek-spora-ttt-query-geometry-20261116.json'


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'adapter': SOURCE / 'adapters.pt',
             'source_report': SOURCE / 'result.json', 'scale': SCALE}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    source = json.loads(paths['source_report'].read_text(encoding='utf-8'))
    scale = json.loads(paths['scale'].read_text(encoding='utf-8'))
    adapter = torch.load(paths['adapter'], map_location='cpu', weights_only=True)
    if (hashes['base'] != base.WEIGHT_SHA or hashes['adapter'] != source['adapter_sha256']
            or adapter['base_sha256'] != hashes['base'] or scale['source_sha256']['adapter'] != hashes['adapter']):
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
        raise ValueError('Expected one token per fact')
    memories = {kind: fresh_memory(wrappers) for kind in ('ordinary', 'protected')}
    write_keys = {layer: {} for layer in wrappers}
    for (name, _), cache in zip(EVENTS, caches):
        sequential_ntp_write(memories['ordinary'], cache['keys'], cache['targets'],
                             eta=adapter['eta'], ridge=adapter['ridge'])
        for layer, weight in memories['protected'].items():
            key, target = cache['keys'][layer][0], cache['targets'][layer][0]
            protected = [value for person, value in write_keys[layer].items() if person != name]
            protected_write(weight, key, target, protected, eta=adapter['eta'], ridge=adapter['ridge'])
            write_keys[layer][name] = key.detach().clone()
    rows = []
    for person in NAMES + UNKNOWN:
        prompt = pilot.closed_think_inputs(tokenizer, f'请只回答{person}喜欢喝什么饮料。', 'cuda')
        modes = {}
        for mode, memory in memories.items():
            captured, handles = {}, []
            for layer, wrapper in wrappers.items():
                def capture(module, args, output, layer=layer):
                    captured[layer] = args[0][0, -1].detach().float()
                handles.append(wrapper.base.register_forward_hook(capture))
            try:
                with torch.inference_mode(), use_memory(memory):
                    model(**prompt, use_cache=False, return_dict=True)
            finally:
                for handle in handles:
                    handle.remove()
            layers = {}
            for layer, query in captured.items():
                people = list(write_keys[layer])
                bank = torch.stack([write_keys[layer][name] for name in people])
                cosine = F.normalize(bank, dim=-1) @ F.normalize(query, dim=0)
                winner = int(cosine.argmax())
                read = F.linear(query.unsqueeze(0), memory[layer])[0]
                layers[str(layer)] = {'cosines': {name: float(cosine[i]) for i, name in enumerate(people)},
                                      'nearest': people[winner], 'nearest_score': float(cosine[winner]),
                                      'target_score': float(cosine[people.index(person)]) if person in people else None,
                                      'memory_read_norm': float(read.norm()), 'query_norm': float(query.norm())}
            modes[mode] = layers
        rows.append({'name': person, 'known': person in NAMES, 'modes': modes})
        print(json.dumps({'name': person}, ensure_ascii=True), flush=True)
    summary = {}
    for mode in memories:
        summary[mode] = {}
        for layer in wrappers:
            known = [row for row in rows if row['known']]
            summary[mode][str(layer)] = {'known': len(known),
                                         'nearest_is_subject': sum(row['modes'][mode][str(layer)]['nearest'] == row['name'] for row in known),
                                         'mean_target_cosine': sum(row['modes'][mode][str(layer)]['target_score'] for row in known) / len(known),
                                         'mean_nearest_cosine': sum(row['modes'][mode][str(layer)]['nearest_score'] for row in rows) / len(rows)}
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    result = {'summary': summary, 'rows': rows, 'source_sha256': hashes,
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Eight authored people, repeated values, two corrections and two unknown names.',
                              'Entity grouping and value positions are provided by the experiment.',
                              'Cosine nearest-key is a diagnostic and is not the actual decoder read algorithm.',
                              'Measures only the final prompt token at each layer, not generated-token trajectories.',
                              'No persistent reload, calibrated unknown rejection or natural dialogue evaluation.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
