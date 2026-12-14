"""Inspect teacher-forced token ranks, gates and slot attention by step."""
import argparse
import json
import math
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
from scripts.deepseek_spora_attentive_sequence_pilot import OUT as HEAD_DIR, aligned_pairs
from scripts.deepseek_spora_attentive_sequence_reload import load_nonbase
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from scripts.deepseek_spora_output_aware_writer import norm_vectors
from spora.research_attentive_semantic_head import AttentiveSemanticHead
from spora.semantic_text_writer import TextSemanticWriter, value_positions

OUT = ROOT / 'runs/deepseek-spora-attentive-sequence-diagnostic-20261116.json'


def main(source_dir=HEAD_DIR, output=OUT):
    if output.exists():
        raise FileExistsError(output)
    start = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    head_report = json.loads((source_dir / 'result.json').read_text(encoding='utf-8'))
    writer_report = json.loads((SOURCE / 'result.json').read_text(encoding='utf-8'))
    head_path, writer_path = source_dir / 'attentive-head.pt', SOURCE / 'writer.pt'
    head_sha, writer_sha = base.sha(head_path), base.sha(writer_path)
    if head_report['candidate_sha256'] != head_sha or head_report['writer_sha256'] != writer_sha:
        raise ValueError('Candidate provenance mismatch')
    head_data = torch.load(head_path, map_location='cpu', weights_only=True)
    writer_data = torch.load(writer_path, map_location='cpu', weights_only=True)
    paths = {i: PAIR / f'layer-{i}.pt' for i in (6, 12)}
    hashes = {str(i): base.sha(path) for i, path in paths.items()}
    if (head_data['base_sha256'] != base.WEIGHT_SHA or head_data['writer_sha256'] != writer_sha
            or head_data['layer_sha256'] != hashes):
        raise ValueError('Candidate binding mismatch')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    train_values = head_report['train_values']
    held_values = writer_report['held_values']
    train_pairs = aligned_pairs(tokenizer, train_values, 73, prior.TRAIN_NAMES)[:8]
    held_pairs = aligned_pairs(tokenizer, held_values, 17, prior.HELD_NAMES)[:8]
    if len(train_pairs) != 8 or len(held_pairs) != 8:
        raise ValueError('Insufficient diagnostic pairs')
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index, path in paths.items():
        model.model.layers[index] = _load_candidate(path, index, model).eval()
    writer = TextSemanticWriter(model.config.hidden_size).to('cuda').eval()
    writer.load_state_dict(writer_data['state'], strict=True)
    head = AttentiveSemanticHead(model.lm_head, rank=head_data['rank'], gain=head_data['gain'],
                                 max_slots=head_data['max_slots'],
                                 count_aware=head_data.get('count_aware', False)).to('cuda').eval()
    load_nonbase(head, head_data['state'])
    rows = []
    for split, names, groups in (('train', prior.TRAIN_NAMES, (('single', train_values[:8]), ('pair', train_pairs))),
                                  ('held', prior.HELD_NAMES, (('single', held_values[:8]), ('pair', held_pairs)))):
        for name in names:
            prompt = pilot.closed_think_inputs(tokenizer, f'{name}喜欢喝什么饮料？', 'cuda')
            for kind, values in groups:
                for value in values:
                    encoded, positions = value_positions(tokenizer, f'{name}喜欢喝{value}。', value)
                    encoded = {key: tensor.to('cuda') for key, tensor in encoded.items()}
                    target = encoded['input_ids'][0, positions].tolist()
                    target_ids = torch.tensor([target], dtype=torch.long, device='cuda')
                    query_ids = torch.cat((prompt['input_ids'], target_ids), dim=1)
                    with torch.inference_mode():
                        fact = model.model(**encoded, output_hidden_states=True, use_cache=False,
                                           return_dict=True).hidden_states[1][0, positions].float()
                        slots = norm_vectors(writer(fact), writer_data['train_norm']).unsqueeze(0)
                        hidden = model.model(input_ids=query_ids, use_cache=False,
                                             return_dict=True).last_hidden_state.float()
                        hidden = hidden[:, prompt['input_ids'].shape[1] - 1:]
                        mask = torch.ones(slots.shape[:2], dtype=torch.bool, device='cuda')
                        query = head.query(head.norm(hidden))
                        keys = head.key(F.normalize(slots, dim=-1)) + head.slot_positions[:slots.shape[1]]
                        attention = (query @ keys.transpose(-1, -2) / math.sqrt(keys.shape[-1])).softmax(-1)
                        gates = torch.sigmoid(head.control_logits(hidden, mask))
                        adjusted = head.adjusted_sequence(hidden, slots, mask)
                        logits = head.base(adjusted.to(head.base.weight.dtype)).float()[0]
                        expected = target + [tokenizer.eos_token_id]
                        steps = []
                        for index, token in enumerate(expected):
                            scores = logits[index]
                            steps.append({'expected': token, 'top1': int(scores.argmax()),
                                          'rank': int((scores > scores[token]).sum()) + 1,
                                          'eos_top1': int(scores.argmax()) == tokenizer.eos_token_id,
                                          'attention': attention[0, index].tolist(),
                                          'gates': gates[0, index].tolist()})
                    rows.append({'split': split, 'kind': kind, 'name': name, 'value': value,
                                 'target': target, 'steps': steps})
            print(json.dumps({'split': split, 'name': name, 'rows': len(rows)}, ensure_ascii=True), flush=True)
    if (base.sha(head_path) != head_sha or base.sha(writer_path) != writer_sha
            or base.sha(base.MODEL / 'model.safetensors') != base.WEIGHT_SHA
            or any(base.sha(path) != hashes[str(i)] for i, path in paths.items())):
        raise ValueError('Protected input changed')
    summary = {}
    for split in ('train', 'held'):
        for kind in ('single', 'pair'):
            subset = [row for row in rows if row['split'] == split and row['kind'] == kind]
            count = len(subset)
            summary[f'{split}_{kind}'] = {'cases': count,
                                          'first_top1': sum(r['steps'][0]['rank'] == 1 for r in subset),
                                          'last_top1': sum(r['steps'][-1]['rank'] == 1 for r in subset)}
            if kind == 'pair':
                summary[f'{split}_{kind}']['second_top1'] = sum(r['steps'][1]['rank'] == 1 for r in subset)
                summary[f'{split}_{kind}']['second_is_eos'] = sum(r['steps'][1]['eos_top1'] for r in subset)
                summary[f'{split}_{kind}']['mean_attention_first_at_first'] = sum(r['steps'][0]['attention'][0] for r in subset) / count
                summary[f'{split}_{kind}']['mean_attention_second_at_second'] = sum(r['steps'][1]['attention'][1] for r in subset) / count
    result = {'summary': summary, 'rows': rows, 'base_sha256': base.WEIGHT_SHA,
              'head_sha256': head_sha, 'writer_sha256': writer_sha, 'layer_sha256': hashes,
              'seconds': time.perf_counter() - start, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Teacher forcing supplies all prior answer tokens; not actual free generation.',
                              'Two names per split and first eight single values or synthetic pairs.',
                              'Fact spans and all memory vectors are oracle inputs; no EOS vector is stored.',
                              'Existing writer and prior head have development exposure to held token identities.',
                              'Attention and gates are diagnostics, not proof of causal explanation.']}
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=HEAD_DIR)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    main(args.source, args.output)
