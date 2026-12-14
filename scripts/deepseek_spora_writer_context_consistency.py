"""Distill isolated-token writer vectors into paired-fact writer vectors.

Research-only: boundaries and relevant slots are oracle-provided. The reader
was trained with the original writer and is deliberately held fixed here.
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
from spora.language_training import atomic_save
from spora.research_attentive_semantic_head import AttentiveSemanticHead, use_attentive_slots
from spora.semantic_text_writer import TextSemanticWriter, value_positions

HEAD = ROOT / 'runs/deepseek-spora-attentive-count-aware-20261116'
OUT = ROOT / 'runs/deepseek-spora-writer-context-consistency-20261116'
SEED, STEPS = 98431, 512


def extract(model, tokenizer, cases):
    """Return frozen shallow features for aligned value spans."""
    result = []
    for start in range(0, len(cases), 8):
        batch = [value_positions(tokenizer, fact, value) for fact, value in cases[start:start + 8]]
        length = max(item[0]['input_ids'].shape[1] for item in batch)
        ids = torch.full((len(batch), length), tokenizer.pad_token_id, device='cuda', dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, (encoded, _) in enumerate(batch):
            tokens = encoded['input_ids'][0].to('cuda')
            ids[i, :len(tokens)] = tokens
            mask[i, :len(tokens)] = 1
        with torch.inference_mode():
            states = model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True,
                                 use_cache=False, return_dict=True).hidden_states[1].float()
            result.extend(states[i, positions].cpu().clone() for i, (_, positions) in enumerate(batch))
    return result


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    start = time.perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    head_report = json.loads((HEAD / 'result.json').read_text(encoding='utf-8'))
    writer_report = json.loads((SOURCE / 'result.json').read_text(encoding='utf-8'))
    paths = {'head': HEAD / 'attentive-head.pt', 'writer': SOURCE / 'writer.pt',
             'base': base.MODEL / 'model.safetensors',
             'layer6': PAIR / 'layer-6.pt', 'layer12': PAIR / 'layer-12.pt'}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    if (hashes['base'] != base.WEIGHT_SHA or hashes['writer'] != writer_report['writer_sha256']
            or hashes['writer'] != head_report['writer_sha256'] or hashes['head'] != head_report['candidate_sha256']):
        raise ValueError('Source provenance mismatch')
    head_data = torch.load(paths['head'], map_location='cpu', weights_only=True)
    writer_data = torch.load(paths['writer'], map_location='cpu', weights_only=True)
    if head_data['layer_sha256'] != {'6': hashes['layer6'], '12': hashes['layer12']}:
        raise ValueError('Layer binding mismatch')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    train = head_report['train_values']
    held = writer_report['held_values']
    if set(train) & set(held):
        raise ValueError('Training and held values overlap')
    train_pairs = aligned_pairs(tokenizer, train, 73, prior.TRAIN_NAMES)
    held_pairs = aligned_pairs(tokenizer, held, 17, prior.HELD_NAMES)[:8]
    if len(train_pairs) < 128 or len(held_pairs) != 8:
        raise ValueError('Insufficient pairs')
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    model.requires_grad_(False)
    original = TextSemanticWriter(model.config.hidden_size).to('cuda').eval()
    original.load_state_dict(writer_data['state'], strict=True)
    original.requires_grad_(False)
    candidate = TextSemanticWriter(model.config.hidden_size).to('cuda')
    candidate.load_state_dict(writer_data['state'], strict=True)
    head = AttentiveSemanticHead(model.lm_head, rank=head_data['rank'], gain=head_data['gain'],
                                 max_slots=head_data['max_slots'],
                                 count_aware=head_data.get('count_aware', False)).to('cuda').eval()
    load_nonbase(head, head_data['state'])
    head.requires_grad_(False)
    cases = []
    for name in prior.TRAIN_NAMES:
        for value in train_pairs:
            token_ids = tokenizer.encode(value, add_special_tokens=False)
            second = tokenizer.decode([token_ids[1]])
            if tokenizer.encode(second, add_special_tokens=False) != [token_ids[1]]:
                raise ValueError('Cannot isolate second token')
            cases.extend(((f'{name}喜欢喝{value}。', value), (f'{name}喜欢喝{second}。', second)))
    features = extract(model, tokenizer, cases)
    pair_features = torch.stack(features[::2]).to('cuda')
    isolated_features = torch.stack([item[0] for item in features[1::2]]).to('cuda')
    with torch.no_grad():
        desired_first = original(pair_features[:, 0])
        desired_second = original(isolated_features)
    sampler = torch.Generator(device='cpu').manual_seed(SEED)
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=5e-5, weight_decay=0, foreach=False)
    trace = []
    candidate.train()
    for step in range(STEPS):
        indexes = torch.randint(pair_features.shape[0], (32,), generator=sampler).to('cuda')
        first = candidate(pair_features[indexes, 0])
        second = candidate(pair_features[indexes, 1])
        loss_first = 1 - F.cosine_similarity(first, desired_first[indexes], dim=-1).mean()
        loss_second = 1 - F.cosine_similarity(second, desired_second[indexes], dim=-1).mean()
        loss = loss_second + loss_first
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(candidate.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step == 0 or (step + 1) % 128 == 0:
            trace.append({'step': step + 1, 'first_loss': float(loss_first.detach()),
                          'second_loss': float(loss_second.detach())})
            print(json.dumps(trace[-1]), flush=True)
    candidate.eval()
    model.lm_head = head
    rows = []
    with torch.inference_mode():
        for name in prior.HELD_NAMES:
            prompt = pilot.closed_think_inputs(tokenizer, f'{name}喜欢喝什么饮料？', 'cuda')
            for value in held_pairs:
                encoded, positions = value_positions(tokenizer, f'{name}喜欢喝{value}。', value)
                encoded = {key: tensor.to('cuda') for key, tensor in encoded.items()}
                hidden = model.model(**encoded, output_hidden_states=True, use_cache=False,
                                     return_dict=True).hidden_states[1][0, positions].float()
                target = tokenizer.encode(value, add_special_tokens=False)
                outputs = {}
                for label, writer in (('original', original), ('candidate', candidate)):
                    slots = norm_vectors(writer(hidden), writer_data['train_norm'])
                    with use_attentive_slots(slots):
                        generated = model.generate(**prompt, use_cache=True, do_sample=False, max_new_tokens=12,
                                                   pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
                    tail = generated[0, prompt['input_ids'].shape[1]:].tolist()
                    outputs[label] = {'ids': tail, 'exact': tail == target + [tokenizer.eos_token_id],
                                      'first': bool(tail and tail[0] == target[0]),
                                      'text': tokenizer.decode(tail, skip_special_tokens=True).strip()}
                rows.append({'name': name, 'value': value, 'target': target, 'outputs': outputs})
            print(json.dumps({'name': name, 'rows': len(rows)}, ensure_ascii=True), flush=True)
    summary = {'cases': len(rows)}
    for label in ('original', 'candidate'):
        summary[label] = {metric: sum(row['outputs'][label][metric] for row in rows) for metric in ('exact', 'first')}
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    OUT.mkdir()
    candidate_path = OUT / 'writer.pt'
    atomic_save({'format': 'spora-context-consistency-writer-experiment-v1',
                 'state': {key: value.detach().cpu() for key, value in candidate.state_dict().items()},
                 'source_sha256': hashes, 'seed': SEED, 'steps': STEPS, 'train_norm': writer_data['train_norm']},
                candidate_path)
    report = {'summary': summary, 'rows': rows, 'trace': trace, 'train_pairs': len(train_pairs),
              'source_sha256': hashes, 'candidate_sha256': base.sha(candidate_path),
              'seconds': time.perf_counter() - start, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Oracle facts and token boundaries; no autonomous retrieval.',
                              'Reader remains bound to the original writer and is tested without retraining.',
                              'Isolated target is the original writer output, not ground truth.',
                              'Development has previously exposed held values; only two names and eight pairs each.',
                              'The initial single-token writer and reader have their own training exposure.',
                              'No new-relation or natural-fact evaluation; single-run result.']}
    with (OUT / 'result.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
