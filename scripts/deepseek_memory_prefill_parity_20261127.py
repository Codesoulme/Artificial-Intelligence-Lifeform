"""Verify full-prefix and split KV-cache inference are equivalent."""
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from scripts.deepseek_addressed_read import closed_think_inputs
from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha
from scripts.deepseek_kernel_question_format_20261127 import selected_cases, build_facts, DATA

OUT = ROOT / 'runs/research/memory-prefill-parity-20261127-v1'
MAX_NEW_TOKENS = 24


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()

    def save(name, data):
        tmp = OUT / (name + '.tmp')
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
        tmp.replace(OUT / name)

    try:
        torch.set_num_threads(2)
        torch.cuda.reset_peak_memory_stats()
        input_paths = {'base': MODEL / 'model.safetensors', 'data': DATA}
        input_hashes = {name: sha(path) for name, path in input_paths.items()}
        _, targets, source_questions = selected_cases(json.loads(DATA.read_text(encoding='utf8')))
        facts = build_facts(targets)
        questions = [q[len('对话中'):] + '请简洁回答。' if q.startswith('对话中') else None
                     for q in source_questions]
        if any(q is None for q in questions):
            raise ValueError('Unexpected question form')

        tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, local_files_only=True, trust_remote_code=False, torch_dtype=torch.float16,
            attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)

        rows = []
        with torch.inference_mode():
            for i, (fact, question) in enumerate(zip(facts, questions)):
                content = fact + '\n' + question
                formatted = tok.apply_chat_template([{'role': 'user', 'content': content}],
                                                     tokenize=False, add_generation_prompt=True)
                full_text = formatted + '</think>\n\n'
                encoded = tok(full_text, return_tensors='pt', add_special_tokens=False,
                              return_offsets_mapping=True)
                full_ids = encoded.input_ids.to('cuda')
                offsets = encoded.offset_mapping[0].tolist()
                boundary = full_text.index(question, full_text.index(fact + '\n'))
                crossing = [(j, pair) for j, pair in enumerate(offsets)
                            if pair[0] < boundary < pair[1]]
                if crossing:
                    raise ValueError(f'Case {i}: tokenizer token crosses fact/question boundary')
                cut = next((j for j, (a, _) in enumerate(offsets) if a >= boundary), len(offsets))
                if cut <= 2 or cut >= full_ids.shape[1]:
                    raise ValueError(f'Case {i}: invalid prefix split {cut}')
                prefix, suffix = full_ids[:, :cut], full_ids[:, cut:]

                full_logits = model(input_ids=full_ids, use_cache=False).logits.float()
                cache = model(input_ids=prefix, use_cache=True).past_key_values.to_legacy_cache()
                cache = tuple((k.detach(), v.detach()) for k, v in cache)
                prefix_length = prefix.shape[1]
                split_logits = model(
                    input_ids=suffix, past_key_values=DynamicCache.from_legacy_cache(cache),
                    attention_mask=torch.ones(1, full_ids.shape[1], device='cuda', dtype=torch.long),
                    cache_position=torch.arange(prefix_length, full_ids.shape[1], device='cuda'),
                    use_cache=False).logits.float()
                diff = (full_logits[:, cut:] - split_logits).abs()
                max_logit_diff = float(diff.max().item())
                exact_logits = torch.equal(full_logits[:, cut:], split_logits)

                full_generated, split_generated = [], []
                for _ in range(MAX_NEW_TOKENS):
                    full_input = torch.cat((full_ids, torch.tensor([full_generated], device='cuda', dtype=torch.long)), 1) \
                        if full_generated else full_ids
                    next_full = int(model(input_ids=full_input, use_cache=False).logits[:, -1].argmax(-1).item())
                    split_input = torch.cat((suffix, torch.tensor([split_generated], device='cuda', dtype=torch.long)), 1) \
                        if split_generated else suffix
                    split_attention = torch.ones(1, prefix_length + split_input.shape[1], device='cuda', dtype=torch.long)
                    split_positions = torch.arange(prefix_length, prefix_length + split_input.shape[1], device='cuda')
                    next_split = int(model(
                        input_ids=split_input, past_key_values=DynamicCache.from_legacy_cache(cache),
                        attention_mask=split_attention, cache_position=split_positions,
                        use_cache=False).logits[:, -1].argmax(-1).item())
                    full_generated.append(next_full)
                    split_generated.append(next_split)
                    if next_full == tok.eos_token_id and next_split == tok.eos_token_id:
                        break

                rows.append({'index': i, 'prefix_tokens': int(prefix_length),
                             'query_tokens': int(suffix.shape[1]), 'max_logit_abs_diff': max_logit_diff,
                             'logits_exact': exact_logits,
                             'greedy_tokens_exact': full_generated == split_generated,
                             'full_text': tok.decode(full_generated, skip_special_tokens=True).strip(),
                             'split_text': tok.decode(split_generated, skip_special_tokens=True).strip(),
                             'generated_tokens': len(full_generated)})
                save('progress.json', {'status': 'in_progress', 'rows': rows})
                print(json.dumps({'case': i + 1, 'logits_exact': exact_logits,
                                  'greedy_exact': full_generated == split_generated,
                                  'max_logit_abs_diff': max_logit_diff}), flush=True)

        after = {name: sha(path) for name, path in input_paths.items()}
        if after != input_hashes:
            raise ValueError('Protected inputs changed during run')
        save('result.json', {'status': 'complete', 'rows': rows, 'input_hashes': input_hashes,
                             'input_hashes_after': after, 'model_revision': 'ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562',
                             'tokenizer_files_sha256': hashlib.sha256((MODEL / 'tokenizer.json').read_bytes()).hexdigest(),
                             'seconds': time.perf_counter() - start,
                             'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                             'limitations': ['Implementation equivalence only; no memory capacity or generalization claim.',
                                             'Previously examined dialogue-derived development cases.',
                                             'No training or formal individual read/write.']})
        save('progress.json', {'status': 'complete', 'rows': rows})
        print(json.dumps({'complete': True, 'rows': len(rows), 'protected_inputs_unchanged': hashes_equal(input_hashes, after)}), flush=True)
    except BaseException:
        (OUT / 'error.txt').write_text(traceback.format_exc(), encoding='utf8')
        raise


def hashes_equal(left, right):
    return left == right


if __name__ == '__main__':
    main()
