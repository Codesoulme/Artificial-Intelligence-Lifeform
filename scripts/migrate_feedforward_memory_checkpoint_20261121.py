"""Move a bounded SPORA memory read into one compatible Qwen feed-forward path."""

import argparse
import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit_awake_feedforward_memory import history_cases
from audit_awake_language_layers import QUESTIONS
from audit_awake_multiturn_layers import score_memory
from deepseek_output_aligned_memory import MODEL, torch
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from spora.integrated_checkpoint import load_integrated, save_integrated
from transformers import AutoTokenizer


SOURCE = ROOT / 'runs/qwen-compatible-persistent-v2/integrated.pt'


def ordinary_prompts(tokenizer):
    return [tokenizer.encode(
        tokenizer.apply_chat_template([{'role': 'user', 'content': question}],
                                       tokenize=False, add_generation_prompt=True)
        + '</think>\n\n', add_special_tokens=False)
        for question in QUESTIONS[:3]]


@torch.inference_mode()
def generate(decoder, tokenizer, ids, memory_state=None, memory_args=None):
    prompt = torch.tensor([ids], device='cuda')
    kwargs = {} if memory_args is None else dict(memory_args)
    output = decoder.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                              do_sample=False, use_cache=True, max_new_tokens=48,
                              temperature=None, top_p=None,
                              pad_token_id=tokenizer.pad_token_id,
                              eos_token_id=tokenizer.eos_token_id,
                              memory_state=memory_state, **kwargs)
    return output[0, len(ids):].tolist()


def ordinary(decoder, tokenizer):
    return [generate(decoder, tokenizer, ids) for ids in ordinary_prompts(tokenizer)]


def memory_rows(decoder, tokenizer, organism, state):
    _, cases = history_cases(organism)
    rows = score_memory(decoder, tokenizer, cases)
    return rows, cases


def main(output, layer, fraction):
    if output.exists():
        raise FileExistsError(output)
    if not 0. < fraction <= 1.:
        raise ValueError('fraction must be in (0, 1]')
    output.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed()
    decoder, organism, state = load_integrated(SOURCE, base, MODEL)
    decoder.eval().requires_grad_(False)
    replacement_indices = tuple(
        index for index, module in enumerate(decoder.base.model.layers)
        if module.__class__.__name__ == 'SPORALayerReplacement')
    before = ordinary(decoder, tokenizer)
    memory_before, _ = memory_rows(decoder, tokenizer, organism, state)
    decoder.use_feedforward_memory(layer, fraction=fraction)
    after = ordinary(decoder, tokenizer)
    if before != after:
        raise ValueError('Memory-free ordinary generation changed')
    memory_after, _ = memory_rows(decoder, tokenizer, organism, state)
    fractions = {layer: fraction}
    save_integrated(output, organism, state, decoder.reader, MODEL, decoder.layer_indices,
                    replacements={index: decoder.base.model.layers[index]
                                  for index in replacement_indices},
                    output_adapter=decoder.output_adapter,
                    feedforward_fractions=fractions,
                    compatible_layers=decoder.compatible_block_indices,
                    position_table_max_position=decoder.position_table_max_position)
    del decoder, organism, state, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    restored_base = load_full_streamed()
    restored, restored_organism, restored_state = load_integrated(output, restored_base, MODEL)
    restored.eval().requires_grad_(False)
    reloaded = ordinary(restored, tokenizer)
    if reloaded != after:
        raise ValueError('Reloaded ordinary generation changed')
    memory_reload, _ = memory_rows(restored, tokenizer, restored_organism, restored_state)
    payload = torch.load(output, map_location='cpu', weights_only=True)
    metadata = payload['metadata']
    result = {
        'format': 'spora-qwen-compatible-feedforward-memory-v1',
        'source': str(SOURCE),
        'layer': layer,
        'fraction': fraction,
        'replacement_layers': list(replacement_indices),
        'compatible_layers': list(restored.compatible_block_indices),
        'position_table_max_position': restored.position_table_max_position,
        'metadata_feedforward_fractions': metadata.get('feedforward_fractions'),
        'ordinary_same_before_after': before == after,
        'ordinary_same_after_reload': after == reloaded,
        'memory_before': memory_before,
        'memory_after': memory_after,
        'memory_after_reload': memory_reload,
        'memory_correct_before': sum(row['correct'] for row in memory_before),
        'memory_correct_after': sum(row['correct'] for row in memory_after),
        'memory_correct_after_reload': sum(row['correct'] for row in memory_reload),
    }
    (output.parent / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                encoding='utf-8')
    print(json.dumps({key: result[key] for key in (
        'layer', 'fraction', 'ordinary_same_before_after',
        'ordinary_same_after_reload', 'memory_correct_before',
        'memory_correct_after', 'memory_correct_after_reload')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--layer', type=int, default=5)
    parser.add_argument('--fraction', type=float, default=.15)
    args = parser.parse_args()
    main(args.output, args.layer, args.fraction)
