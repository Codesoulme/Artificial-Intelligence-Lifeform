"""Fit a small query-to-write-key alignment diagnostic for fast memory reads."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]
import torch
from torch.nn import functional as F
from scripts import deepseek_local_baseline as base
from scripts.deepseek_spora_ttt_joint_writer_reader_pilot import fact_cache
from scripts.deepseek_spora_ttt_persistence_interference import EVENTS, QUESTIONS, SOURCE
from scripts.deepseek_spora_ttt_protected_scale_probe import NAMES
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_ttt_key_interference import diagnostics
from spora.research_ttt_ntp import attach_read_adapters, fresh_memory, install, sequential_ntp_write

OUT = ROOT / 'runs/deepseek-spora-ttt-query-key-alignment-20261116.json'
TRAIN = (('小林', '酸奶'), ('阿宁', '豆浆'), ('小雨', '咖啡'), ('阿哲', '果汁'))
HELD = (('小赵', '豆浆'), ('小郑', '咖啡'), ('小王', '酸奶'), ('小孙', '果汁'))


def ridge_map(x, y, ridge=1.):
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError('Ridge inputs must share rows')
    identity = torch.eye(x.shape[1], dtype=x.dtype)
    return torch.linalg.solve(x.T @ x + ridge * identity, x.T @ y)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    start = time.perf_counter()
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

    def capture(name, value, question):
        fact = f'{name}喜欢喝{value}。'
        cache = fact_cache(model, tokenizer, wrappers, fact, value)
        prompt = tokenizer(question, return_tensors='pt', add_special_tokens=False).to('cuda')
        captured = {}
        handles = []
        for layer, wrapper in wrappers.items():
            def hook(module, args, output, layer=layer):
                captured[layer] = args[0][0, -1].detach().float().cpu()
            handles.append(wrapper.base.register_forward_hook(hook))
        try:
            with torch.inference_mode():
                model(**prompt, use_cache=False, return_dict=True)
        finally:
            for handle in handles:
                handle.remove()
        return cache, captured

    train_rows, held_rows = [], []
    for name, value in TRAIN + HELD:
        question = f'请只回答{name}喜欢喝什么饮料。'
        cache, query = capture(name, value, question)
        train_rows.append({'name': name, 'value': value, 'cache': cache, 'query': query,
                           'question': question, 'split': 'train' if (name, value) in TRAIN else 'held'})
    alignment = {}
    for layer in wrappers:
        train_x = torch.stack([row['query'][layer] for row in train_rows if row['split'] == 'train'])
        train_y = torch.stack([row['cache']['keys'][layer][0].cpu() for row in train_rows if row['split'] == 'train'])
        weight = ridge_map(train_x, train_y, ridge=10.)
        train_pred = F.normalize(train_x @ weight, dim=-1)
        train_target = F.normalize(train_y, dim=-1)
        held_x = torch.stack([row['query'][layer] for row in train_rows if row['split'] == 'held'])
        held_y = torch.stack([row['cache']['keys'][layer][0].cpu() for row in train_rows if row['split'] == 'held'])
        held_pred = F.normalize(held_x @ weight, dim=-1)
        held_target = F.normalize(held_y, dim=-1)
        alignment[str(layer)] = {'train_cosine': (train_pred * train_target).sum(-1).tolist(),
                                 'held_cosine': (held_pred * held_target).sum(-1).tolist(),
                                 'train_mean': float((train_pred * train_target).sum(-1).mean()),
                                 'held_mean': float((held_pred * held_target).sum(-1).mean()),
                                 'weight': weight.tolist()}
    if any(base.sha(path) != hashes[key] for path, key in [(paths['base'], 'base'), (paths['adapter'], 'adapter'),
                                                            (paths['source_report'], 'source_report')]):
        raise ValueError('Protected input changed')
    result = {'alignment': alignment, 'train_names': [name for name, _ in TRAIN],
              'held_names': [name for name, _ in HELD], 'source_sha256': hashes,
              'seconds': time.perf_counter() - start, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Only four training and four held synthetic names.',
                              'Oracle fact boundaries and person/value associations.',
                              'Ridge fit is a diagnostic, not integrated into fast-weight reads.',
                              'Query vector is the final prompt state and does not model generation trajectories.',
                              'No unknown rejection, persistence, correction or natural dialogue.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({layer: {key: value for key, value in data.items() if key.endswith('mean')}
                      for layer, data in alignment.items()}), flush=True)


if __name__ == '__main__':
    main()
