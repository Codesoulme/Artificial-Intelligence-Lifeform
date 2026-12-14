"""Audit content-based current/history page selection on the fused SPORA reader.

The caller supplies the memory address but omits ``memory_slots`` in the
automatic condition.  NativeSPORAMemoryReader then scores every supplied page
and mixes their outputs.  This is a research audit only; it never writes the
individual or the integrated checkpoint.
"""

import argparse
import time
from pathlib import Path

from audit_awake_feedforward_memory import history_cases
from audit_awake_language_layers import load_layer_pair
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from train_awake_fused_state_reader_20261121 import configure_fused_state
from train_awake_dialogue_recovery import memory_logits


def without_slot(memory):
    result = dict(memory)
    result.pop('memory_slots', None)
    return result


def prompt_ids(tokenizer, question):
    rendered = tokenizer.apply_chat_template(
        [dict(role='user', content=question)], tokenize=False,
        add_generation_prompt=True,
    ) + '</think>\n\n'
    return tokenizer.encode(rendered, add_special_tokens=False)


@torch.inference_mode()
def score(decoder, tokenizer, question, expected, memory, max_new_tokens):
    prompt = prompt_ids(tokenizer, question)
    target = tokenizer.encode(expected, add_special_tokens=False) + [tokenizer.eos_token_id]
    logits = memory_logits(decoder, prompt, target, memory)
    first = logits[0]
    first_target = target[0]
    rank = int((first > first[first_target]).sum().item()) + 1
    generation_memory = dict(memory)
    generation_memory['use_cache'] = False
    generated = decoder.generate(
        input_ids=torch.tensor([prompt], device='cuda'),
        attention_mask=torch.ones((1, len(prompt)), dtype=torch.long, device='cuda'),
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        **generation_memory,
    )
    tokens = generated[0, len(prompt):].tolist()
    answer = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    return {
        'question': question,
        'expected': expected,
        'answer': answer,
        'tokens': tokens,
        'expected_tokens': target,
        'first_token_rank': rank,
        'exact_tokens': tokens == target,
        'contains_expected': expected in answer,
        'eos': bool(tokens and tokens[-1] == tokenizer.eos_token_id),
    }


def main(output: Path, reader_path: Path, max_new_tokens: int):
    if output.exists():
        raise FileExistsError(output)
    if not reader_path.is_file():
        raise FileNotFoundError(reader_path)
    started = time.perf_counter()
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    report = read(reader_path.parent / 'result.json')
    if report.get('reader_sha256') != sha(reader_path):
        raise ValueError('Reader digest does not match its report')
    configure_fused_state(decoder, originals, report['fraction'])
    payload = torch.load(reader_path, map_location='cpu', weights_only=True)
    decoder.reader.load_state_dict(payload['state'], strict=True)
    _, rows = history_cases(organism)

    conditions = ('explicit', 'automatic')
    all_rows = []
    for question, expected, memory, _ in rows:
        for condition in conditions:
            selected = memory if condition == 'explicit' else without_slot(memory)
            result = score(decoder, tokenizer, question, expected, selected, max_new_tokens)
            all_rows.append({'condition': condition, **result})
            print(condition, question, result['answer'], result['first_token_rank'], flush=True)

    summaries = {}
    for condition in conditions:
        selected = [row for row in all_rows if row['condition'] == condition]
        summaries[condition] = {
            'rows': len(selected),
            'exact_tokens': sum(row['exact_tokens'] for row in selected),
            'contains_expected': sum(row['contains_expected'] for row in selected),
            'first_token_rank_1': sum(row['first_token_rank'] == 1 for row in selected),
            'natural_end': sum(row['eos'] for row in selected),
            'mean_first_token_rank': sum(row['first_token_rank'] for row in selected) / len(selected),
        }
    sources = {
        str(SOURCE): sha(SOURCE),
        str(MODEL / 'model.safetensors'): sha(MODEL / 'model.safetensors'),
        str(reader_path): sha(reader_path),
    }
    write(output, {
        'format': 'spora-awake-automatic-history-routing-audit-v1',
        'sources': sources,
        'reader_fraction': report['fraction'],
        'conditions': conditions,
        'summary': summaries,
        'rows': all_rows,
        'max_new_tokens': max_new_tokens,
        'seconds': time.perf_counter() - started,
    })
    print(summaries, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reader', type=Path, required=True)
    parser.add_argument('--max-new-tokens', type=int, default=8)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error('Expected a positive generation budget')
    main(args.output, args.reader, args.max_new_tokens)
