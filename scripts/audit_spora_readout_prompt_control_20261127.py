"""Research-only paired prompt-format control; no memory is read or written."""
import gc
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from transformers import AutoTokenizer
from scripts import deepseek_spora_runtime_chat as runtime
from scripts.deepseek_addressed_read import closed_think_inputs
from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_readout_ablation_20261127 import FILLER
from spora.language_training import frozen_digest

OUTPUT = ROOT / 'runs/research/readout-prompt-control-20261127-v1'
CASES = (('小林', '酸奶', '豆浆'), ('阿宁', '豆浆', '酸奶'))
MAX_NEW = 96


def persist(rows, complete, started, checkpoint_hash):
    payload = {'status': 'complete' if complete else 'in_progress', 'rows': rows,
               'base_sha256': WEIGHT_SHA, 'integrated_checkpoint_sha256': checkpoint_hash,
               'max_new_tokens': MAX_NEW, 'seconds': time.perf_counter() - started,
               'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
               'limitations': ['Controlled diagnostic; not a chat or persistent-memory evaluation.',
                               'The fact-present condition provides the answer in the prompt.',
                               'Greedy decoding differs from the official sampling recommendation.',
                               'Original versus integrated combines several changes.',
                               'Outputs require manual review; think content is not final answer.']}
    temporary = OUTPUT / 'result.tmp'
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(OUTPUT / 'result.json')


def run():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Base weight mismatch')
    checkpoint_hash = sha(runtime.CHECKPOINT)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        runtime.WORKING_CHECKPOINT = Path(directory) / 'unused.pt'
        for arm in ('original', 'integrated'):
            chat = None
            if arm == 'original':
                model = load_full_streamed().eval()
            else:
                chat = runtime.load_chat(base_loader=lambda: load_full_streamed(skip_replaced=(6, 12)))
                model = chat.decoder.eval()
                before = frozen_digest(chat.organism, chat.state)
            model.requires_grad_(False)
            for name, answer, other in CASES:
                for present in (True, False):
                    fact = f'{name}现在喜欢喝{answer}。' if present else ''
                    question = FILLER * 3 + fact + f'{name}现在喜欢哪种饮料？请简短回答。'
                    for style in ('open_think', 'closed_think'):
                        if style == 'closed_think':
                            inputs = closed_think_inputs(tokenizer, question, 'cuda')
                        else:
                            prompt = tokenizer.apply_chat_template(
                                [{'role': 'user', 'content': question}], tokenize=False,
                                add_generation_prompt=True)
                            inputs = tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to('cuda')
                        torch.cuda.synchronize()
                        row_started = time.perf_counter()
                        with torch.inference_mode():
                            ids = model.generate(**inputs, use_cache=True, max_new_tokens=MAX_NEW,
                                                 do_sample=False, pad_token_id=tokenizer.pad_token_id,
                                                 eos_token_id=tokenizer.eos_token_id)
                        torch.cuda.synchronize()
                        tail = ids[0, inputs['input_ids'].shape[1]:].tolist()
                        decoded = tokenizer.decode(tail, skip_special_tokens=True).strip()
                        closed = '</think>' in decoded
                        final = decoded.split('</think>', 1)[1].strip() if closed else (
                            decoded if style == 'closed_think' else None)
                        rows.append({'arm': arm, 'name': name, 'fact_present': present,
                                     'format': style, 'prompt': question, 'target_if_present': answer,
                                     'other_value': other, 'tokens': tail, 'text': decoded,
                                     'final_answer': final, 'think_closed': closed,
                                     'ended_eos': tokenizer.eos_token_id in tail,
                                     'seconds': time.perf_counter() - row_started})
                        persist(rows, False, started, checkpoint_hash)
                        print(json.dumps({'completed': len(rows), 'arm': arm, 'format': style,
                                          'fact_present': present, 'text': decoded}, ensure_ascii=False), flush=True)
            if chat is not None and frozen_digest(chat.organism, chat.state) != before:
                raise ValueError('Loaded individual changed')
            del model, chat
            gc.collect()
            torch.cuda.empty_cache()
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA or sha(runtime.CHECKPOINT) != checkpoint_hash:
        raise ValueError('Protected source changed')
    persist(rows, True, started, checkpoint_hash)


if __name__ == '__main__':
    run()
