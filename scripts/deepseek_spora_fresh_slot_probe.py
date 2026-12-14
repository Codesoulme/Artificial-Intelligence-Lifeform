"""Probe new names, values and relations with correct, wrong and absent slots."""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]
import torch
from scripts import deepseek_local_baseline as base
from scripts import deepseek_spora_text_writer_broad_generalization as prior
from scripts import deepseek_spora_ttt_read_adapter_pilot as pilot
from scripts.deepseek_spora_adaptive_stop_pilot import SOURCE
from scripts.deepseek_spora_attentive_sequence_reload import load_nonbase
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from scripts.deepseek_spora_output_aware_writer import norm_vectors
from spora.research_attentive_semantic_head import AttentiveSemanticHead, use_attentive_slots
from spora.semantic_text_writer import TextSemanticWriter, value_positions

HEAD = ROOT / 'runs/deepseek-spora-attentive-count-aware-20261116'
OUT = ROOT / 'runs/deepseek-spora-fresh-slot-probe-20261116.json'
NAMES = ('阿岚', '小冉')
RELATIONS = (('{name}喜欢喝{value}。', '{name}喜欢喝什么饮料？'),
             ('{name}住在{value}。', '{name}住在哪里？'))


def main(output=OUT, candidate_path=None, head_dir=HEAD):
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    head_report = json.loads((head_dir / 'result.json').read_text(encoding='utf-8'))
    writer_report = json.loads((SOURCE / 'result.json').read_text(encoding='utf-8'))
    paths = {'head': head_dir / 'attentive-head.pt', 'writer': SOURCE / 'writer.pt',
             'base': base.MODEL / 'model.safetensors',
             'layer6': PAIR / 'layer-6.pt', 'layer12': PAIR / 'layer-12.pt'}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    if (hashes['head'] != head_report['candidate_sha256']
            or hashes['writer'] != writer_report['writer_sha256'] or hashes['base'] != base.WEIGHT_SHA):
        raise ValueError('Source provenance mismatch')
    head_data = torch.load(paths['head'], map_location='cpu', weights_only=True)
    writer_data = torch.load(paths['writer'], map_location='cpu', weights_only=True)
    if head_data['layer_sha256'] != {'6': hashes['layer6'], '12': hashes['layer12']}:
        raise ValueError('Layer binding mismatch')
    if candidate_path is not None:
        candidate = torch.load(candidate_path, map_location='cpu', weights_only=True)
        candidate_sources = candidate.get('source_sha256', {})
        if (candidate.get('format') != 'spora-context-consistency-writer-experiment-v1'
                or any(candidate_sources.get(key) != hashes[key] for key in ('writer', 'base', 'layer6', 'layer12'))
                or candidate.get('train_norm') != writer_data['train_norm']):
            raise ValueError('Candidate writer provenance mismatch')
        writer_data['state'] = candidate['state']
        hashes['candidate'] = base.sha(candidate_path)
    if head_report['writer_sha256'] != hashes.get('candidate', hashes['writer']):
        raise ValueError('Head and selected writer are not bound')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    excluded = set(head_report['train_values']) | set(writer_report['train_values']) | set(writer_report['held_values'])
    candidates = [value for value in prior.stable_cjk_pool(tokenizer) if value not in excluded]
    random.Random(76301).shuffle(candidates)
    pairs = []
    for i in range(0, len(candidates) - 1, 2):
        value = candidates[i] + candidates[i + 1]
        expected = tokenizer.encode(candidates[i], add_special_tokens=False) + tokenizer.encode(candidates[i + 1], add_special_tokens=False)
        if tokenizer.encode(value, add_special_tokens=False) != expected:
            continue
        try:
            if any(len(value_positions(tokenizer, fact.format(name=name, value=value), value)[1]) != 2
                   for name in NAMES for fact, _ in RELATIONS):
                continue
        except ValueError:
            continue
        pairs.append(value)
        if len(pairs) == 5:
            break
    if len(pairs) != 5:
        raise ValueError('Insufficient fresh aligned values')
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    writer = TextSemanticWriter(model.config.hidden_size).to('cuda').eval()
    writer.load_state_dict(writer_data['state'], strict=True)
    head = AttentiveSemanticHead(model.lm_head, rank=head_data['rank'], gain=head_data['gain'],
                                 max_slots=head_data['max_slots'],
                                 count_aware=head_data.get('count_aware', False)).to('cuda').eval()
    load_nonbase(head, head_data['state'])
    model.lm_head = head
    rows = []
    with torch.inference_mode():
        for name in NAMES:
            for relation, (fact_template, question_template) in enumerate(RELATIONS):
                prompt = pilot.closed_think_inputs(tokenizer, question_template.format(name=name), 'cuda')
                for i, value in enumerate(pairs[:4]):
                    def slots_for(selected):
                        fact = fact_template.format(name=name, value=selected)
                        encoded, positions = value_positions(tokenizer, fact, selected)
                        encoded = {key: tensor.to('cuda') for key, tensor in encoded.items()}
                        hidden = model.model(**encoded, output_hidden_states=True, use_cache=False,
                                             return_dict=True).hidden_states[1][0, positions].float()
                        return norm_vectors(writer(hidden), writer_data['train_norm'])
                    slots, wrong = slots_for(value), slots_for(pairs[i + 1])
                    target = tokenizer.encode(value, add_special_tokens=False)
                    wrong_target = tokenizer.encode(pairs[i + 1], add_special_tokens=False)
                    outputs = {}
                    for mode in ('absent', 'correct', 'wrong'):
                        if mode == 'absent':
                            generated = model.generate(**prompt, use_cache=True, do_sample=False, max_new_tokens=12,
                                                       pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
                        else:
                            with use_attentive_slots(slots if mode == 'correct' else wrong):
                                generated = model.generate(**prompt, use_cache=True, do_sample=False, max_new_tokens=12,
                                                           pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
                        tail = generated[0, prompt['input_ids'].shape[1]:].tolist()
                        outputs[mode] = {'ids': tail, 'text': tokenizer.decode(tail, skip_special_tokens=True).strip(),
                                         'exact_target': tail == target + [tokenizer.eos_token_id],
                                         'exact_wrong': tail == wrong_target + [tokenizer.eos_token_id],
                                         'first_target': bool(tail and tail[0] == target[0])}
                    rows.append({'name': name, 'relation': relation, 'value': value, 'wrong_value': pairs[i + 1],
                                 'target_ids': target, 'outputs': outputs})
                print(json.dumps({'name': name, 'relation': relation, 'rows': len(rows)}, ensure_ascii=True), flush=True)
    summary = {}
    for relation in range(len(RELATIONS)):
        selected = [row for row in rows if row['relation'] == relation]
        summary[str(relation)] = {'cases': len(selected),
                                  'correct_exact': sum(row['outputs']['correct']['exact_target'] for row in selected),
                                  'correct_first': sum(row['outputs']['correct']['first_target'] for row in selected),
                                  'wrong_exact_wrong': sum(row['outputs']['wrong']['exact_wrong'] for row in selected),
                                  'absent_exact': sum(row['outputs']['absent']['exact_target'] for row in selected),
                                  'correct_differs_absent': sum(row['outputs']['correct']['ids'] != row['outputs']['absent']['ids'] for row in selected),
                                  'wrong_differs_correct': sum(row['outputs']['wrong']['ids'] != row['outputs']['correct']['ids'] for row in selected)}
    if (any(base.sha(path) != hashes[key] for key, path in paths.items())
            or (candidate_path is not None and base.sha(candidate_path) != hashes['candidate'])):
        raise ValueError('Protected input changed')
    result = {'summary': summary, 'rows': rows, 'source_sha256': hashes,
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Oracle fact spans and one relevant slot sequence supplied directly.',
                              'New values exclude the recorded writer and head train/held lists, but may have been sampled as negatives or used in other experiments.',
                              'Random character pairs are synthetic; residence names need not be real.',
                              'No autonomous retrieval, persistence, natural dialogue evaluation or independent training seeds.',
                              'Wrong-memory intervention is a causal sensitivity check, not a conflict-resolution test.',
                              'Candidate writer and reader, when provided, are experimental artifacts.']}
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--head-dir', type=Path, default=HEAD)
    args = parser.parse_args()
    main(args.output, args.candidate, args.head_dir)
