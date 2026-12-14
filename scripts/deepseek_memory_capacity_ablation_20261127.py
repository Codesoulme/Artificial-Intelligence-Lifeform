"""Compare full fact KV, compressed KV and prompt control in an isolated copy."""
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
from scripts.deepseek_residual_kv_writer_20261127 import ResidualWriter

RUN = ROOT / 'runs/research/residual-kv-writer-20261127-v1'
OUT = ROOT / 'runs/research/memory-capacity-ablation-20261127-v1'
MAX_NEW_TOKENS = 24


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    def save(name, data):
        tmp = OUT / (name + '.tmp')
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
        tmp.replace(OUT / name)

    try:
        torch.set_num_threads(2)
        torch.cuda.reset_peak_memory_stats()
        paths = {'base': MODEL / 'model.safetensors', 'candidate': RUN / 'candidate.pt',
                 'candidate_report': RUN / 'result.json', 'data': DATA}
        hashes = {name: sha(path) for name, path in paths.items()}
        report = json.loads(paths['candidate_report'].read_text(encoding='utf8'))
        if hashes['base'] != WEIGHT_SHA or hashes['candidate'] != report['candidate_sha256']:
            raise ValueError('Protected model or candidate digest mismatch')
        payload = torch.load(paths['candidate'], map_location='cpu', weights_only=True)
        if payload['base_sha256'] != WEIGHT_SHA:
            raise ValueError('Candidate was trained from another base')

        _, targets, source_questions = selected_cases(json.loads(DATA.read_text(encoding='utf8')))
        facts = build_facts(targets)
        questions = []
        for question in source_questions:
            if not question.startswith('对话中'):
                raise ValueError('Unexpected source question form')
            questions.append(question[len('对话中'):] + '请简洁回答。')

        tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, local_files_only=True, trust_remote_code=False, torch_dtype=torch.float16,
            attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
        writer = ResidualWriter(model.config.num_hidden_layers).to('cuda').eval()
        writer.load_state_dict(payload['writer'], strict=True)
        writer.requires_grad_(False)

        def plain(text):
            return closed_think_inputs(tok, text, 'cuda')['input_ids']

        header = plain('')[:, :2]
        if header.shape[1] != 2:
            raise ValueError('Unexpected chat header length')
        with torch.inference_mode():
            header_cache = tuple((k.detach(), v.detach()) for k, v in
                                 model(input_ids=header, use_cache=True).past_key_values.to_legacy_cache())

        def encode_fact(fact, offset=0):
            ids = tok(fact + '\n', add_special_tokens=False, return_tensors='pt').input_ids.to('cuda')
            kwargs = {}
            if offset:
                kwargs['position_ids'] = torch.arange(offset, offset + ids.shape[1], device='cuda').unsqueeze(0)
            cache = model(input_ids=ids, use_cache=True, **kwargs).past_key_values.to_legacy_cache()
            return tuple((k.detach().float(), v.detach().float()) for k, v in cache)

        def generate(question, memory=None, textual_fact=None):
            prompt = question if textual_fact is None else textual_fact + '\n' + question
            ids = plain(prompt)
            if not torch.equal(ids[:, :2], header):
                raise ValueError('Question chat header mismatch')
            suffix = ids[:, 2:]
            if memory is None:
                generated = []
                for _ in range(MAX_NEW_TOKENS):
                    current = torch.tensor([generated], device='cuda', dtype=torch.long) if generated else None
                    seq = suffix if current is None else torch.cat((suffix, current), dim=1)
                    logits = model(input_ids=torch.cat((header, seq), dim=1), use_cache=False).logits[:, -1]
                    token = int(logits.argmax(-1).item())
                    generated.append(token)
                    if token == tok.eos_token_id:
                        break
            else:
                entries = tuple((torch.cat((hk, memory[i][0].to(hk.dtype)), dim=2),
                                 torch.cat((hv, memory[i][1].to(hv.dtype)), dim=2))
                                for i, (hk, hv) in enumerate(header_cache))
                prefix = entries[0][0].shape[2]
                generated = []
                for _ in range(MAX_NEW_TOKENS):
                    current = torch.tensor([generated], device='cuda', dtype=torch.long) if generated else None
                    seq = suffix if current is None else torch.cat((suffix, current), dim=1)
                    cache = DynamicCache.from_legacy_cache(entries)
                    mask = torch.ones(1, prefix + seq.shape[1], device='cuda', dtype=torch.long)
                    positions = torch.arange(prefix, prefix + seq.shape[1], device='cuda')
                    logits = model(input_ids=seq, past_key_values=cache, attention_mask=mask,
                                    cache_position=positions, use_cache=False).logits[:, -1]
                    token = int(logits.argmax(-1).item())
                    generated.append(token)
                    if token == tok.eos_token_id:
                        break
            return {'text': tok.decode(generated, skip_special_tokens=True).strip(),
                    'tokens': generated, 'terminated': bool(generated and generated[-1] == tok.eos_token_id)}

        rows = []
        with torch.inference_mode():
            for i, (fact, question, target) in enumerate(zip(facts, questions, targets)):
                raw_cache = encode_fact(fact, offset=header.shape[1])
                compressed_cache = writer(encode_fact(fact))
                variants = [
                    ('off', None, None),
                    ('full_token_kv', raw_cache, None),
                    ('two_slot_compressed_kv', compressed_cache, None),
                    ('explicit_fact_prompt', None, fact),
                ]
                for condition, memory, prompt_fact in variants:
                    result = generate(question, memory=memory, textual_fact=prompt_fact)
                    rows.append({'index': i, 'condition': condition, 'target_in_output': target in result['text'],
                                 'question': question, 'target': target, **result})
                save('progress.json', {'status': 'in_progress', 'rows': rows})
                print(json.dumps({'case': i + 1, 'rows': len(rows)}), flush=True)

        after = {name: sha(path) for name, path in paths.items()}
        if after != hashes:
            raise ValueError('Protected input changed during run')
        save('result.json', {'status': 'complete', 'rows': rows, 'input_hashes': hashes,
                             'input_hashes_after': after, 'max_new_tokens': MAX_NEW_TOKENS,
                             'seconds': time.perf_counter() - started,
                             'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                             'limitations': [
                                 'Eight previously examined dialogue-derived values; no independent generalization.',
                                 'Facts and memory states are manually provided; no autonomous extraction or routing.',
                                 'Full and compressed KV use different positional treatment by design.',
                                 'String presence is only a screening measure; outputs require semantic review.',
                                 'No formal individual, checkpoint, persistent write, or restart was used.']})
        save('progress.json', {'status': 'complete', 'rows': rows})
        print(json.dumps({'complete': True, 'rows': len(rows), 'protected_inputs_unchanged': hashes == after,
                          'seconds': time.perf_counter() - started}), flush=True)
    except BaseException:
        (OUT / 'error.txt').write_text(traceback.format_exc(), encoding='utf8')
        raise


if __name__ == '__main__':
    main()
