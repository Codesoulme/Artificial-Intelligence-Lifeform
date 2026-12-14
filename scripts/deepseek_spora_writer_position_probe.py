"""Compare second-slot vectors in paired and isolated fact contexts.

This oracle-bound diagnostic holds the decoder state and first slot fixed. It
does not test fact extraction, retrieval, or autonomous memory formation.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]
import torch
from torch.nn import functional as F
from scripts import deepseek_local_baseline as base
from scripts import deepseek_spora_text_writer_broad_generalization as prior
from scripts import deepseek_spora_ttt_read_adapter_pilot as pilot
from scripts.deepseek_spora_adaptive_stop_pilot import SOURCE
from scripts.deepseek_spora_attentive_sequence_pilot import aligned_pairs
from scripts.deepseek_spora_attentive_sequence_reload import load_nonbase
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from scripts.deepseek_spora_output_aware_writer import norm_vectors
from spora.research_attentive_semantic_head import AttentiveSemanticHead
from spora.semantic_text_writer import TextSemanticWriter, value_positions

HEAD = ROOT / 'runs/deepseek-spora-attentive-count-aware-20261116'
OUT = ROOT / 'runs/deepseek-spora-writer-position-probe-20261116.json'


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    start = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    head_report = json.loads((HEAD / 'result.json').read_text(encoding='utf-8'))
    writer_report = json.loads((SOURCE / 'result.json').read_text(encoding='utf-8'))
    paths = {'head': HEAD / 'attentive-head.pt', 'writer': SOURCE / 'writer.pt',
             'base': base.MODEL / 'model.safetensors',
             'layer6': PAIR / 'layer-6.pt', 'layer12': PAIR / 'layer-12.pt'}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    if (hashes['head'] != head_report['candidate_sha256'] or hashes['writer'] != head_report['writer_sha256']
            or hashes['writer'] != writer_report['writer_sha256'] or hashes['base'] != base.WEIGHT_SHA):
        raise ValueError('Source provenance mismatch')
    head_data = torch.load(paths['head'], map_location='cpu', weights_only=True)
    writer_data = torch.load(paths['writer'], map_location='cpu', weights_only=True)
    if head_data['layer_sha256'] != {'6': hashes['layer6'], '12': hashes['layer12']}:
        raise ValueError('Layer binding mismatch')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    writer = TextSemanticWriter(model.config.hidden_size).to('cuda').eval()
    writer.load_state_dict(writer_data['state'], strict=True)
    head = AttentiveSemanticHead(model.lm_head, rank=head_data['rank'], gain=head_data['gain'],
                                 max_slots=head_data['max_slots'],
                                 count_aware=head_data.get('count_aware', False)).to('cuda').eval()
    load_nonbase(head, head_data['state'])

    def encode(name, value):
        encoded, positions = value_positions(tokenizer, f'{name}喜欢喝{value}。', value)
        encoded = {key: tensor.to('cuda') for key, tensor in encoded.items()}
        result = model.model(**encoded, output_hidden_states=True, use_cache=False, return_dict=True)
        hidden = result.hidden_states[1][0, positions].float()
        return norm_vectors(writer(hidden), writer_data['train_norm'])

    rows = []
    splits = (('train', prior.TRAIN_NAMES, head_report['train_values'], 73),
              ('held', prior.HELD_NAMES, writer_report['held_values'], 17))
    with torch.inference_mode():
        for split, names, values, offset in splits:
            pairs = aligned_pairs(tokenizer, values, offset, names)[:8]
            if len(pairs) != 8:
                raise ValueError('Insufficient aligned pairs')
            for name in names:
                prompt = pilot.closed_think_inputs(tokenizer, f'{name}喜欢喝什么饮料？', 'cuda')
                for value in pairs:
                    tokens = tokenizer.encode(value, add_special_tokens=False)
                    second_text = tokenizer.decode([tokens[1]])
                    if tokenizer.encode(second_text, add_special_tokens=False) != [tokens[1]]:
                        raise ValueError('Second token cannot be isolated')
                    pair_slots = encode(name, value)
                    isolated = encode(name, second_text)
                    if pair_slots.shape[0] != 2 or isolated.shape[0] != 1:
                        raise ValueError('Unexpected slot count')
                    ids = torch.cat((prompt['input_ids'], torch.tensor([[tokens[0]]], device='cuda')), dim=1)
                    hidden = model.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state[:, -1:]
                    mask = torch.ones((1, 2), dtype=torch.bool, device='cuda')
                    variants = {'pair': pair_slots, 'isolated_second': torch.stack((pair_slots[0], isolated[0]))}
                    scores = {}
                    for label, slots in variants.items():
                        adjusted = head.adjusted_sequence(hidden, slots.unsqueeze(0), mask)
                        logits = head.base(adjusted.to(head.base.weight.dtype)).float()[0, 0]
                        target = tokens[1]
                        scores[label] = {'rank': int((logits > logits[target]).sum()) + 1,
                                         'top1': int(logits.argmax()),
                                         'target_logit': float(logits[target]),
                                         'eos_logit': float(logits[tokenizer.eos_token_id])}
                    rows.append({'split': split, 'name': name, 'value': value, 'tokens': tokens,
                                 'slot_cosine': float(F.cosine_similarity(pair_slots[1], isolated[0], dim=0)),
                                 'scores': scores})
            print(json.dumps({'split': split, 'rows': len(rows)}), flush=True)
    summary = {}
    for split in ('train', 'held'):
        selected = [row for row in rows if row['split'] == split]
        summary[split] = {'cases': len(selected),
                          'pair_top1': sum(row['scores']['pair']['rank'] == 1 for row in selected),
                          'isolated_top1': sum(row['scores']['isolated_second']['rank'] == 1 for row in selected),
                          'improved_rank': sum(row['scores']['isolated_second']['rank'] < row['scores']['pair']['rank'] for row in selected),
                          'worsened_rank': sum(row['scores']['isolated_second']['rank'] > row['scores']['pair']['rank'] for row in selected),
                          'mean_slot_cosine': sum(row['slot_cosine'] for row in selected) / len(selected)}
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    result = {'summary': summary, 'rows': rows, 'source_sha256': hashes,
              'seconds': time.perf_counter() - start, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Teacher forced first answer token; target spans and slots are oracle provided.',
                              'Only the second slot is replaced; the reader and decoder state are unchanged.',
                              'The writer and heads were developed using the held values.',
                              'Isolation changes fact context as well as token position; causality is limited.',
                              'Sixteen synthetic pairs per split; no autonomous routing or free generation.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
