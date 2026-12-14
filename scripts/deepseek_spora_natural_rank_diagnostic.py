"""Diagnose first-token recall on natural facts using full-vocabulary ranks.

The oracle direction directly uses the target output weight, so it is an
upper-bound intervention, not a memory implementation or a valid evaluation.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]
import torch
from torch.nn import functional as F
from scripts import deepseek_local_baseline as base
from scripts import deepseek_spora_ttt_read_adapter_pilot as pilot
from scripts.deepseek_spora_adaptive_stop_pilot import SOURCE
from scripts.deepseek_spora_attentive_sequence_reload import load_nonbase
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from scripts.deepseek_spora_natural_fact_comparison import CASES, RELATIONS, UNSEEN_CASES
from scripts.deepseek_spora_output_aware_writer import norm_vectors
from spora.research_attentive_semantic_head import AttentiveSemanticHead
from spora.semantic_text_writer import TextSemanticWriter, value_positions, value_positions_retokenized

SOURCE_DIR = ROOT / 'runs/deepseek-spora-attentive-multirelation-20261116'
OUT = ROOT / 'runs/deepseek-spora-natural-rank-diagnostic-20261116.json'


def score(logits, target, tokenizer):
    logits = logits.float().flatten()
    top = int(logits.argmax())
    return {'target_rank': int((logits > logits[target]).sum()) + 1,
            'target_logit': float(logits[target]), 'top_logit': float(logits[top]),
            'top_token': top, 'top_text': tokenizer.decode([top], skip_special_tokens=False)}


def main(output=OUT):
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt', 'writer': SOURCE_DIR / 'writer.pt',
             'head': SOURCE_DIR / 'attentive-head.pt', 'report': SOURCE_DIR / 'result.json',
             'original_writer': SOURCE / 'writer.pt'}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    report = json.loads(paths['report'].read_text(encoding='utf-8'))
    writer_data = torch.load(paths['writer'], map_location='cpu', weights_only=True)
    head_data = torch.load(paths['head'], map_location='cpu', weights_only=True)
    if (hashes['base'] != base.WEIGHT_SHA or report['candidate_sha256'] != hashes['head']
            or report['writer_sha256'] != hashes['writer'] or head_data['writer_sha256'] != hashes['writer']
            or head_data['base_sha256'] != hashes['base']
            or head_data['layer_sha256'] != {'6': hashes['layer6'], '12': hashes['layer12']}
            or writer_data.get('source_sha256', {}).get('writer') != hashes['original_writer']):
        raise ValueError('Artifact provenance mismatch')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    train_ids = {token for value in report['train_values'] for token in tokenizer.encode(value, add_special_tokens=False)}
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    writer = TextSemanticWriter(model.config.hidden_size).to('cuda').eval()
    writer.load_state_dict(writer_data['state'], strict=True)
    head = AttentiveSemanticHead(model.lm_head, rank=head_data['rank'], gain=head_data['gain'],
                                 max_slots=head_data['max_slots'],
                                 count_aware=head_data.get('count_aware', False)).to('cuda').eval()
    load_nonbase(head, head_data['state'])
    rows = []
    with torch.inference_mode():
        for name, relation, value, wrong in CASES + UNSEEN_CASES:
            fact_format, question_format = RELATIONS[relation]
            fact = fact_format.format(name=name, value=value)
            try:
                encoded, positions = value_positions(tokenizer, fact, value)
                retokenized = False
            except ValueError:
                encoded, positions = value_positions_retokenized(tokenizer, fact, value)
                retokenized = True
            if len(positions) > head.max_slots:
                raise ValueError('Too many fact slots')
            encoded = {key: item.to('cuda') for key, item in encoded.items()}
            prompt = pilot.closed_think_inputs(tokenizer, question_format.format(name=name), 'cuda')
            fact_hidden = model.model(**encoded, output_hidden_states=True, use_cache=False,
                                      return_dict=True).hidden_states[1][0, positions].float()
            query = model.model(**prompt, use_cache=False, return_dict=True).last_hidden_state[:, -1:].float()
            slots = norm_vectors(writer(fact_hidden), writer_data['train_norm']).unsqueeze(0)
            mask = torch.ones(slots.shape[:2], dtype=torch.bool, device='cuda')
            target = tokenizer.encode(value, add_special_tokens=False)[0]
            memory_hidden = head.adjusted_sequence(query, slots, mask)
            no_memory = head.base(query.to(head.base.weight.dtype))
            with_memory = head.base(memory_hidden.to(head.base.weight.dtype))
            trained_gain = head.gain
            sweep = {}
            for gain in (16., 32., 48., 64., 96., 128.):
                head.gain = gain
                hidden = head.adjusted_sequence(query, slots, mask)
                sweep[str(int(gain))] = score(head.base(hidden.to(head.base.weight.dtype)), target, tokenizer)
            head.gain = trained_gain
            ideal_direction = F.normalize(head.base.weight[target].float(), dim=0) * writer_data['train_norm']
            oracle_hidden = query + head.gain * ideal_direction.reshape(1, 1, -1)
            ideal_logits = head.base(oracle_hidden.to(head.base.weight.dtype))
            vector = slots[0, 0]
            rows.append({'name': name, 'relation': relation, 'value': value, 'target_token': target,
                         'target_in_reader_training_targets': target in train_ids,
                         'fact_retokenized': retokenized,
                         'slot_output_direction_cosine': float(F.cosine_similarity(vector, ideal_direction, dim=0)),
                         'no_memory': score(no_memory, target, tokenizer),
                         'memory': score(with_memory, target, tokenizer),
                         'gain_sweep': sweep,
                         'oracle_output_direction': score(ideal_logits, target, tokenizer)})
    summary = {}
    for relation in sorted(RELATIONS):
        selected = [row for row in rows if row['relation'] == relation]
        summary[relation] = {'cases': len(selected),
                             'target_in_training': sum(row['target_in_reader_training_targets'] for row in selected),
                             'memory_top1': sum(row['memory']['target_rank'] == 1 for row in selected),
                             'oracle_top1': sum(row['oracle_output_direction']['target_rank'] == 1 for row in selected),
                             'memory_rank_improved': sum(row['memory']['target_rank'] < row['no_memory']['target_rank'] for row in selected),
                             'gain_top1': {gain: sum(row['gain_sweep'][gain]['target_rank'] == 1 for row in selected)
                                           for gain in ('16', '32', '48', '64', '96', '128')}}
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    result = {'summary': summary, 'rows': rows, 'source_sha256': hashes,
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['First token only; no actual generation or multi-token answer correctness.',
                              'Known facts, boundaries and slots are supplied directly.',
                              'Training membership refers to recorded positive target IDs, not negative sampling or prior model exposure.',
                              'Oracle uses the correct output token weight directly and is not a usable memory technique.',
                              'Oracle bypasses learned gates and attention; it is not a causal attribution.',
                              'Exploratory gain sweep is evaluated on development cases, not independent tuning or free generation.',
                              'Twelve hand-selected fictional facts; no independent significance claim.']}
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    main(args.output)
