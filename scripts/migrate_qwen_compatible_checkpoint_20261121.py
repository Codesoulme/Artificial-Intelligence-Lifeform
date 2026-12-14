"""Persist a function-preserving SPORA ownership transition for Qwen layers."""

import argparse
import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit_awake_language_layers import load_layer_pair
from audit_awake_ordinary_generation import QUESTIONS
from deepseek_output_aligned_memory import MODEL, SOURCE, torch
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from spora.integrated_checkpoint import load_integrated, save_integrated


def prompts(tokenizer):
    return [tokenizer.encode(
        tokenizer.apply_chat_template([{'role': 'user', 'content': question}],
                                       tokenize=False, add_generation_prompt=True)
        + '</think>\n\n', add_special_tokens=False)
        for question in QUESTIONS[:3]]


@torch.inference_mode()
def greedy(decoder, tokenizer, ids, limit=48):
    prompt = torch.tensor([ids], device='cuda')
    output = decoder.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                              do_sample=False, use_cache=True, max_new_tokens=limit,
                              temperature=None, top_p=None,
                              pad_token_id=tokenizer.pad_token_id,
                              eos_token_id=tokenizer.eos_token_id)
    return output[0, len(ids):].tolist()


def main(output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    decoder, tokenizer, _, replacements, organism, state = load_layer_pair()
    decoder.eval().requires_grad_(False)
    before = [greedy(decoder, tokenizer, ids) for ids in prompts(tokenizer)]
    replacement_indices = set(replacements)
    compatible = tuple(index for index in range(len(decoder.base.model.layers))
                       if index not in replacement_indices)
    decoder.migrate_pretrained_blocks(compatible)
    decoder.migrate_position_encoder(768)
    position_table_max_position = decoder.position_table_max_position
    after = [greedy(decoder, tokenizer, ids) for ids in prompts(tokenizer)]
    if before != after:
        raise ValueError('Compatible migration changed ordinary greedy generation')

    feedforward_fractions = {
        index: float(getattr(decoder.base.model.layers[index], 'feedforward_fraction', 0.))
        for index in decoder.layer_indices
        if float(getattr(decoder.base.model.layers[index], 'feedforward_fraction', 0.)) != 0.
    }
    save_integrated(output, organism, state, decoder.reader, MODEL, decoder.layer_indices,
                    replacements=replacements,
                    output_adapter=decoder.output_adapter,
                    feedforward_fractions=feedforward_fractions,
                    compatible_layers=decoder.compatible_block_indices,
                    position_table_max_position=position_table_max_position)
    del decoder, organism, state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    fresh = load_full_streamed()
    restored, restored_organism, restored_state = load_integrated(output, fresh, MODEL)
    restored.eval().requires_grad_(False)
    reloaded = [greedy(restored, tokenizer, ids) for ids in prompts(tokenizer)]
    if after != reloaded:
        raise ValueError('Reloaded compatible checkpoint changed ordinary generation')
    metadata = torch.load(output, map_location='cpu', weights_only=True)['metadata']
    result = {
        'format': 'spora-qwen-compatible-checkpoint-v1',
        'compatible_layers': list(compatible),
        'replacement_layers': sorted(replacement_indices),
        'ordinary_generation_before_migration': before,
        'ordinary_generation_after_migration': after,
        'ordinary_generation_after_reload': reloaded,
        'metadata_compatible_layers': metadata.get('compatible_layers'),
        'reload_compatible_layers': list(restored.compatible_block_indices),
        'position_table_max_position': metadata.get('position_table_max_position'),
        'reload_position_table_max_position': restored.position_table_max_position,
        'sources': {'source_checkpoint': str(SOURCE), 'base_model': str(MODEL)},
    }
    (output.parent / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                encoding='utf-8')
    print(json.dumps({key: result[key] for key in (
        'compatible_layers', 'replacement_layers', 'metadata_compatible_layers',
        'reload_compatible_layers')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.output)
