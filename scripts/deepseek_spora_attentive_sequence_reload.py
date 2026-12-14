"""Compare an ordered-slot reader to the earlier averaged-slot reader."""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]
import torch
from scripts import deepseek_local_baseline as base
from scripts import deepseek_spora_text_writer_broad_generalization as prior
from scripts import deepseek_spora_ttt_read_adapter_pilot as pilot
from scripts.deepseek_spora_adaptive_stop_pilot import OUT as ADAPTIVE_DIR, SOURCE
from scripts.deepseek_spora_attentive_sequence_pilot import OUT as HEAD_DIR, aligned_pairs
from scripts.deepseek_spora_broad_writer_phrases import VALUES
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from scripts.deepseek_spora_output_aware_writer import norm_vectors
from spora.research_adaptive_semantic_head import AdaptiveSemanticHead, use_adaptive_slot
from spora.research_attentive_semantic_head import AttentiveSemanticHead, use_attentive_slots
from spora.semantic_text_writer import TextSemanticWriter, value_positions

OUT = ROOT / 'runs/deepseek-spora-attentive-sequence-reload-20261116.json'


def load_nonbase(module, state):
    incompatible = module.load_state_dict(state, strict=False)
    expected = {f'base.{key}' for key in module.base.state_dict()}
    if set(incompatible.missing_keys) != expected or incompatible.unexpected_keys:
        raise ValueError('Head parameters are incomplete')


def main(source_dir=HEAD_DIR, output=OUT, candidate_writer=None):
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    new_report = json.loads((source_dir / 'result.json').read_text(encoding='utf-8'))
    old_report = json.loads((ADAPTIVE_DIR / 'result.json').read_text(encoding='utf-8'))
    writer_report = json.loads((SOURCE / 'result.json').read_text(encoding='utf-8'))
    paths = {'new': source_dir / 'attentive-head.pt', 'old': ADAPTIVE_DIR / 'adaptive-head.pt',
             'writer': SOURCE / 'writer.pt'}
    if candidate_writer is not None:
        paths['candidate_writer'] = candidate_writer
    hashes = {name: base.sha(path) for name, path in paths.items()}
    new_writer_sha = hashes.get('candidate_writer', hashes['writer'])
    if (new_report['candidate_sha256'] != hashes['new'] or new_report['adaptive_sha256'] != hashes['old']
            or new_report['writer_sha256'] != new_writer_sha or old_report['candidate_sha256'] != hashes['old']
            or writer_report['writer_sha256'] != hashes['writer']):
        raise ValueError('Candidate provenance mismatch')
    saved_new, saved_old, saved_writer = [torch.load(paths[key], map_location='cpu', weights_only=True)
                                          for key in ('new', 'old', 'writer')]
    if candidate_writer is not None:
        candidate = torch.load(candidate_writer, map_location='cpu', weights_only=True)
        if (candidate.get('format') != 'spora-context-consistency-writer-experiment-v1'
                or candidate.get('source_sha256', {}).get('writer') != hashes['writer']
                or candidate.get('train_norm') != saved_writer['train_norm']):
            raise ValueError('Candidate writer binding mismatch')
        saved_new_writer = candidate
    else:
        saved_new_writer = saved_writer
    layers = {i: PAIR / f'layer-{i}.pt' for i in (6, 12)}
    layer_hashes = {str(i): base.sha(path) for i, path in layers.items()}
    if (saved_new['base_sha256'] != base.WEIGHT_SHA or saved_new['layer_sha256'] != layer_hashes
            or saved_new['writer_sha256'] != new_writer_sha or saved_new['adaptive_sha256'] != hashes['old']
            or saved_old['layer_sha256'] != layer_hashes):
        raise ValueError('Candidate binding mismatch')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    held = writer_report['held_values']
    pairs = aligned_pairs(tokenizer, held, 17, prior.HELD_NAMES)
    if len(pairs) < 8 or set(held) & set(new_report['train_values']):
        raise ValueError('Insufficient disjoint held pairs')
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for i, path in layers.items():
        model.model.layers[i] = _load_candidate(path, i, model).eval()
    if any(param.is_meta for param in model.parameters()):
        raise ValueError('Unmaterialized parameter')
    writer = TextSemanticWriter(model.config.hidden_size).to('cuda').eval()
    writer.load_state_dict(saved_writer['state'], strict=True)
    new_writer = TextSemanticWriter(model.config.hidden_size).to('cuda').eval()
    new_writer.load_state_dict(saved_new_writer['state'], strict=True)
    base_head = model.lm_head
    old = AdaptiveSemanticHead(base_head, rank=saved_old['rank'], gain=saved_old['gain']).to('cuda').eval()
    load_nonbase(old, saved_old['state'])
    new = AttentiveSemanticHead(base_head, rank=saved_new['rank'], gain=saved_new['gain'],
                                max_slots=saved_new['max_slots'],
                                count_aware=saved_new.get('count_aware', False)).to('cuda').eval()
    load_nonbase(new, saved_new['state'])
    rows = []
    parity = None
    for name in prior.HELD_NAMES:
        prompt = pilot.closed_think_inputs(tokenizer, f'{name}喜欢喝什么饮料？', 'cuda')
        groups = (('held_single', held[:8]), ('held_pair', pairs[:8]), ('phrases', VALUES))
        for group, values in groups:
            for value in values:
                encoded, positions = value_positions(tokenizer, f'{name}喜欢喝{value}。', value)
                encoded = {k: v.to('cuda') for k, v in encoded.items()}
                target = encoded['input_ids'][0, positions].tolist()
                with torch.inference_mode():
                    hidden = model.model(**encoded, output_hidden_states=True, use_cache=False,
                                         return_dict=True).hidden_states[1][0, positions].float()
                    slots = norm_vectors(writer(hidden), saved_writer['train_norm'])
                    new_slots = norm_vectors(new_writer(hidden), saved_writer['train_norm'])
                    outputs = {}
                    modes = ('old_mean', 'attentive', 'reversed') if group == 'held_pair' else ('old_mean', 'attentive')
                    for mode in modes:
                        model.lm_head = old if mode == 'old_mean' else new
                        manager = (use_adaptive_slot(slots.mean(dim=0)) if mode == 'old_mean' else
                                   use_attentive_slots(new_slots.flip(0) if mode == 'reversed' else new_slots))
                        with manager:
                            generated = model.generate(**prompt, use_cache=True, do_sample=False, max_new_tokens=16,
                                                       pad_token_id=tokenizer.pad_token_id,
                                                       eos_token_id=tokenizer.eos_token_id)
                        tail = generated[0, prompt['input_ids'].shape[1]:].tolist()
                        outputs[mode] = {'ids': tail, 'text': tokenizer.decode(tail, skip_special_tokens=True).strip(),
                                         'first_correct': bool(tail and tail[0] == target[0]),
                                         'ended': bool(tail and tail[-1] == tokenizer.eos_token_id),
                                         'exact': tail == target + [tokenizer.eos_token_id],
                                         'reversed_exact': tail == list(reversed(target)) + [tokenizer.eos_token_id]}
                    if parity is None and group == 'held_pair':
                        model.lm_head = new
                        first = torch.tensor([[target[0]]], dtype=torch.long, device='cuda')
                        full_ids = torch.cat((prompt['input_ids'], first), dim=1)
                        with use_attentive_slots(new_slots):
                            full = model(input_ids=full_ids, use_cache=False, return_dict=True).logits.float()
                            prefix = model(**prompt, use_cache=True, logits_to_keep=1, return_dict=True)
                            incremental = model(input_ids=first, past_key_values=prefix.past_key_values,
                                                use_cache=True, logits_to_keep=1, return_dict=True)
                        base_pos = prompt['input_ids'].shape[1] - 1
                        expected = (full[:, base_pos], full[:, base_pos + 1])
                        cached = (prefix.logits[:, -1].float(), incremental.logits[:, -1].float())
                        parity = {'max_abs_error': [float((a - b).abs().max()) for a, b in zip(expected, cached)],
                                  'top1_equal': [bool(torch.equal(a.argmax(-1), b.argmax(-1)))
                                                 for a, b in zip(expected, cached)]}
                rows.append({'name': name, 'group': group, 'value': value, 'target': target, 'outputs': outputs})
            print(json.dumps({'name': name, 'group': group, 'cases': len(rows)}, ensure_ascii=True), flush=True)
    ordinary = []
    for question in ('你好。', '一加一等于几？', '请给我一句休息建议。'):
        prompt = pilot.closed_think_inputs(tokenizer, question, 'cuda')
        outcomes = {}
        with torch.inference_mode():
            for mode, head in (('base', base_head), ('attentive_off', new)):
                model.lm_head = head
                generated = model.generate(**prompt, use_cache=True, do_sample=False, max_new_tokens=24,
                                           pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
                outcomes[mode] = generated[0, prompt['input_ids'].shape[1]:].tolist()
        ordinary.append({'question': question, 'same_tokens': outcomes['base'] == outcomes['attentive_off']})
    if (base.sha(base.MODEL / 'model.safetensors') != base.WEIGHT_SHA
            or any(base.sha(path) != hashes[name] for name, path in paths.items())
            or any(base.sha(path) != layer_hashes[str(i)] for i, path in layers.items())):
        raise ValueError('Protected input changed')
    summary = {}
    for group in ('held_single', 'held_pair', 'phrases'):
        subset = [row for row in rows if row['group'] == group]
        summary[group] = {'cases': len(subset), **{
            mode: {key: sum(r['outputs'][mode][key] for r in subset)
                   for key in ('first_correct', 'ended', 'exact')}
            for mode in ('old_mean', 'attentive')}}
        if group == 'held_pair':
            summary[group]['reversed'] = {'reversed_exact': sum(r['outputs']['reversed']['reversed_exact'] for r in subset),
                                           'original_exact': sum(r['outputs']['reversed']['exact'] for r in subset),
                                           'output_changed': sum(r['outputs']['reversed']['ids'] != r['outputs']['attentive']['ids'] for r in subset)}
    result = {'summary': summary, 'rows': rows, 'parity': parity, 'ordinary': ordinary,
              'base_sha256': base.WEIGHT_SHA, 'source_sha256': hashes, 'layer_sha256': layer_hashes,
              'held_ids_used_as_negative': new_report['held_ids_used_as_negative'],
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Two held names; first eight held singles and eight constructed pairs per name.',
                              'All facts and slot boundaries are provided before the query; no autonomous routing.',
                              'No EOS vector or output-position index is supplied; generation capped at 16 tokens.',
                              'Previously developed writer and head used this held set in earlier work.',
                              'Some held token IDs may have been sampled as negatives during this training.',
                              'No persistent individual, independent factual dataset or general chat evaluation.']}
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=HEAD_DIR)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--candidate-writer', type=Path)
    args = parser.parse_args()
    main(args.source, args.output, args.candidate_writer)
