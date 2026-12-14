"""Offline fast-weight sequential-write, correction and reload diagnostic.

Fact boundaries are supplied by the test. Fast weights are a separate saved
per-individual state, not changes to the original DeepSeek checkpoint.
"""
import argparse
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
from spora.language_training import atomic_save
from spora.research_ttt_ntp import attach_read_adapters, fresh_memory, install, sequential_ntp_write

SOURCE = ROOT / 'runs/deepseek-spora-ttt-selective-crossed-values-20261116'
OUT = ROOT / 'runs/deepseek-spora-ttt-persistence-interference-20261116'
EVENTS = (('小赵', '酸奶'), ('小郑', '咖啡'), ('小赵', '豆浆'))
QUESTIONS = (('小赵', '请只回答小赵喜欢喝什么饮料。'),
             ('小郑', '请只回答小郑喜欢喝什么饮料。'),
             ('小雪', '请只回答小雪喜欢喝什么饮料。'))


def exact(answer, target):
    return target is not None and answer.strip().rstrip('。.!！ ').strip() == target


def main(reload_only=False):
    output_path = OUT / ('reload-result.json' if reload_only else 'result.json')
    state_path = OUT / 'fast-weights.pt'
    if output_path.exists() or (not reload_only and OUT.exists()):
        raise FileExistsError('Refusing to overwrite existing experiment output')
    if reload_only and not state_path.is_file():
        raise FileNotFoundError('Saved fast-weight state is missing')
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    adapter_path = SOURCE / 'adapters.pt'
    report_path = SOURCE / 'result.json'
    protected = {'base': base.MODEL / 'model.safetensors', 'adapter': adapter_path, 'source_report': report_path}
    hashes = {key: base.sha(path) for key, path in protected.items()}
    source_report = json.loads(report_path.read_text(encoding='utf-8'))
    payload = torch.load(adapter_path, map_location='cpu', weights_only=True)
    if (hashes['base'] != base.WEIGHT_SHA or hashes['adapter'] != source_report['adapter_sha256']
            or payload.get('format') != 'spora-ttt-selective-crossed-values-v1'
            or payload['base_sha256'] != hashes['base']):
        raise ValueError('Adapter provenance mismatch')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed().eval()
    wrappers = install(model, tuple(payload['layers']))
    adapters = attach_read_adapters(wrappers, rank=payload['rank'])
    for layer, adapter in adapters.items():
        adapter.load_state_dict(payload['adapters'][str(layer)], strict=True)
    model.requires_grad_(False)
    memory = fresh_memory(wrappers)

    def evaluate(expected):
        rows = []
        for name, question in QUESTIONS:
            result = pilot.generate(model, tokenizer, question, memory)
            rows.append({'name': name, 'question': question, 'answer': result['answer'],
                         'token_ids': result['token_ids'], 'expected': expected.get(name),
                         'exact': exact(result['answer'], expected.get(name))})
        return rows

    if reload_only:
        prior = json.loads((OUT / 'result.json').read_text(encoding='utf-8'))
        state_sha = base.sha(state_path)
        if state_sha != prior['state_sha256']:
            raise ValueError('Saved state digest mismatch')
        state = torch.load(state_path, map_location='cpu', weights_only=True)
        if (state.get('format') != 'spora-ttt-fast-weights-experiment-v1'
                or state.get('base_sha256') != hashes['base'] or state.get('adapter_sha256') != hashes['adapter']
                or set(state['weights']) != {str(key) for key in wrappers}):
            raise ValueError('Saved state binding mismatch')
        for layer, fast in memory.items():
            incoming = state['weights'][str(layer)]
            if incoming.shape != fast.shape or incoming.dtype != fast.dtype or not bool(torch.isfinite(incoming).all()):
                raise ValueError('Saved fast weight is incompatible')
            fast.copy_(incoming.to(fast.device))
        rows = evaluate({'小赵': '豆浆', '小郑': '咖啡'})
        before = prior['stages'][-1]['rows']
        parity = [row['token_ids'] == old['token_ids'] for row, old in zip(rows, before)]
        if len(parity) != len(QUESTIONS):
            raise ValueError('Reload comparison shape mismatch')
        result = {'rows': rows, 'same_tokens_as_saved_process': parity, 'state_sha256': state_sha,
                  'source_sha256': hashes, 'seconds': time.perf_counter() - started,
                  'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                  'limitations': ['Reload test uses the same model version and short synthetic questions.',
                                  'Answers were generated from fast weights and the question, without the facts in the prompt.',
                                  'The saved fast state is a separate experiment artifact, not the original model checkpoint.',
                                  'No crash injection, autonomous boundary detection, identity authentication or natural dialogue.']}
    else:
        stages = [{'stage': 'empty', 'rows': evaluate({})}]
        expected = {}
        for index, (name, value) in enumerate(EVENTS):
            fact = f'{name}喜欢喝{value}。'
            cache = fact_cache(model, tokenizer, wrappers, fact, value)
            sequential_ntp_write(memory, cache['keys'], cache['targets'], eta=payload['eta'], ridge=payload['ridge'])
            expected[name] = value
            stages.append({'stage': f'write_{index + 1}', 'fact': fact, 'rows': evaluate(expected)})
            print(json.dumps({'stage': f'write_{index + 1}', 'expected': expected}, ensure_ascii=True), flush=True)
        OUT.mkdir()
        atomic_save({'format': 'spora-ttt-fast-weights-experiment-v1', 'base_sha256': hashes['base'],
                     'adapter_sha256': hashes['adapter'], 'weights': {str(key): value.detach().cpu() for key, value in memory.items()}},
                    state_path)
        result = {'stages': stages, 'state_sha256': base.sha(state_path), 'state_bytes': state_path.stat().st_size,
                  'source_sha256': hashes, 'seconds': time.perf_counter() - started,
                  'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                  'limitations': ['Three authored facts, two people, one correction and one unseen-name probe.',
                                  'Value boundaries are oracle-supplied at write time.',
                                  'Fact features are captured using the frozen model, without applying prior fast weights.',
                                  'Fast weight is separate per-individual state and is not the base model checkpoint.',
                                  'No confidence or unknown-memory gate, no persistence guarantee or autonomous learning.',
                                  'Source adapter and the chosen training-value examples have prior development exposure.']}
    if any(base.sha(path) != hashes[key] for key, path in protected.items()):
        raise ValueError('Protected input changed')
    with output_path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'reload': reload_only, 'result': result.get('same_tokens_as_saved_process', [
        {'stage': stage['stage'], 'answers': [row['answer'] for row in stage['rows']]} for stage in result.get('stages', [])])},
        ensure_ascii=True), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reload', action='store_true')
    main(parser.parse_args().reload)
