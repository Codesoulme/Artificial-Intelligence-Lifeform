"""Train an ordered-slot reader for single- and two-token factual answers."""
import argparse
import json
import random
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
from scripts.deepseek_spora_adaptive_stop_pilot import OUT as ADAPTIVE_DIR, SOURCE
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from scripts.deepseek_spora_output_aware_writer import GAIN, hard_negative_ids, norm_vectors, sample_output_tokens
from spora.language_training import atomic_save
from spora.research_attentive_semantic_head import AttentiveSemanticHead
from spora.semantic_text_writer import TextSemanticWriter, value_positions, value_positions_retokenized

OUT = ROOT / 'runs/deepseek-spora-attentive-sequence-pilot-20261116'
SEED, STEPS, BATCH, TRAIN_COUNT = 37741, 2048, 16, 256
RELATIONS = (('{name}喜欢喝{value}。', '{name}喜欢喝什么饮料？'),
             ('{name}住在{value}。', '{name}住在哪里？'))


def aligned_pairs(tokenizer, values, offset, names):
    if len(values) < 2 or not 0 < offset < len(values) or len(set(values)) != len(values):
        raise ValueError('Pair vocabulary and offset are invalid')
    pairs = []
    for index, first in enumerate(values):
        second = values[(index + offset) % len(values)]
        target = tokenizer.encode(first, add_special_tokens=False) + tokenizer.encode(second, add_special_tokens=False)
        if len(target) != 2 or tokenizer.encode(first + second, add_special_tokens=False) != target:
            continue
        try:
            for name in names:
                _, positions = value_positions(tokenizer, f'{name}喜欢喝{first + second}。', first + second)
                if len(positions) != 2:
                    raise ValueError('Expected two value tokens')
        except ValueError:
            continue
        pairs.append(first + second)
    return pairs


def prepare(model, tokenizer, writer, norm, cases, token_labels, eos_index, *, raw_features=False):
    """Extract frozen fact slots and teacher-forced answer states in batches."""
    questions = {case.get('question', f"{case['name']}喜欢喝什么饮料？") for case in cases}
    prompts = {question: pilot.closed_think_inputs(tokenizer, question, 'cuda')['input_ids'][0].cpu()
               for question in questions}
    prepared = []
    for case in cases:
        fact_text = case.get('fact', f"{case['name']}喜欢喝{case['value']}。")
        try:
            encoded, positions = value_positions(tokenizer, fact_text, case['value'])
        except ValueError:
            if not case.get('allow_retokenization', False):
                raise
            encoded, positions = value_positions_retokenized(tokenizer, fact_text, case['value'])
        fact = encoded['input_ids'][0]
        answer = fact[positions].tolist()
        if not 1 <= len(answer) <= 2 or any(t not in token_labels for t in answer):
            raise ValueError('Training value must use one or two supervised tokens')
        question = prompts[case.get('question', f"{case['name']}喜欢喝什么饮料？")]
        prepared.append((fact, positions, question, answer))
    states, slots, slot_masks, labels = [], [], [], []
    for start in range(0, len(prepared), 8):
        batch = prepared[start:start + 8]
        fact_len = max(item[0].numel() for item in batch)
        query_len = max(item[2].numel() + len(item[3]) for item in batch)
        fact_ids = torch.full((len(batch), fact_len), tokenizer.pad_token_id, dtype=torch.long, device='cuda')
        fact_mask = torch.zeros_like(fact_ids)
        query_ids = torch.full((len(batch), query_len), tokenizer.pad_token_id, dtype=torch.long, device='cuda')
        query_mask = torch.zeros_like(query_ids)
        for i, (fact, _, question, answer) in enumerate(batch):
            fact_ids[i, :fact.numel()] = fact.to('cuda')
            fact_mask[i, :fact.numel()] = 1
            sequence = torch.cat((question, torch.tensor(answer, dtype=torch.long)))
            query_ids[i, :sequence.numel()] = sequence.to('cuda')
            query_mask[i, :sequence.numel()] = 1
        with torch.inference_mode():
            fact_hidden = model.model(input_ids=fact_ids, attention_mask=fact_mask, use_cache=False,
                                      output_hidden_states=True, return_dict=True).hidden_states[1].float()
            query_hidden = model.model(input_ids=query_ids, attention_mask=query_mask, use_cache=False,
                                       return_dict=True).last_hidden_state.float()
            for i, (_, positions, question, answer) in enumerate(batch):
                encoded = (fact_hidden[i, positions] if raw_features else
                           norm_vectors(writer(fact_hidden[i, positions]), norm))
                padded_slots = torch.zeros(2, encoded.shape[-1], device='cuda')
                padded_slots[:len(positions)] = encoded
                padded_hidden = torch.zeros(3, encoded.shape[-1], device='cuda')
                padded_hidden[:len(answer) + 1] = query_hidden[i, question.numel() - 1:question.numel() + len(answer)]
                states.append(padded_hidden.cpu())
                slots.append(padded_slots.cpu())
                slot_masks.append(torch.tensor([True, len(positions) == 2]))
                labels.append([token_labels[t] for t in answer] + [eos_index] + [-100] * (2 - len(answer)))
        if (start // 8 + 1) % 40 == 0:
            print(json.dumps({'prepared': start + len(batch), 'total': len(prepared)}), flush=True)
    return (torch.stack(states).to('cuda'), torch.stack(slots).to('cuda'),
            torch.stack(slot_masks).to('cuda'), torch.tensor(labels, device='cuda'))


def gate_supervision_loss(logits, labels, eos_index):
    valid = labels != -100
    if logits.shape != (*labels.shape, 2) or not bool(valid.any()):
        raise ValueError('Invalid gate supervision tensors')
    stop = labels == eos_index
    targets = torch.stack((~stop, stop), dim=-1).to(logits.dtype)
    return F.binary_cross_entropy_with_logits(logits[valid], targets[valid])


def main(output=OUT, count_aware=False, gate_supervision=0., writer_candidate=None, joint_writer=False,
         diverse_relations=False):
    if output.exists():
        raise FileExistsError(output)
    if not 0 <= gate_supervision <= 100:
        raise ValueError('Gate supervision must be between 0 and 100')
    started = time.perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    writer_report = json.loads((SOURCE / 'result.json').read_text(encoding='utf-8'))
    prior_report = json.loads((ADAPTIVE_DIR / 'result.json').read_text(encoding='utf-8'))
    original_writer_path, adaptive_path = SOURCE / 'writer.pt', ADAPTIVE_DIR / 'adaptive-head.pt'
    original_writer_sha, adaptive_sha = base.sha(original_writer_path), base.sha(adaptive_path)
    if (writer_report['writer_sha256'] != original_writer_sha or prior_report['candidate_sha256'] != adaptive_sha
            or prior_report['writer_sha256'] != original_writer_sha):
        raise ValueError('Source provenance mismatch')
    original_writer_data = torch.load(original_writer_path, map_location='cpu', weights_only=True)
    writer_path = writer_candidate if writer_candidate is not None else original_writer_path
    writer_sha = base.sha(writer_path)
    writer_data = torch.load(writer_path, map_location='cpu', weights_only=True)
    if writer_candidate is not None:
        sources = writer_data.get('source_sha256', {})
        if (writer_data.get('format') != 'spora-context-consistency-writer-experiment-v1'
                or sources.get('writer') != original_writer_sha or sources.get('base') != base.WEIGHT_SHA
                or writer_data.get('train_norm') != original_writer_data['train_norm']):
            raise ValueError('Candidate writer binding mismatch')
    adaptive_data = torch.load(adaptive_path, map_location='cpu', weights_only=True)
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    train = writer_report['train_values'][:TRAIN_COUNT]
    held = writer_report['held_values']
    if set(train) & set(held):
        raise ValueError('Train and held values overlap')
    pairs = aligned_pairs(tokenizer, train, 73, prior.TRAIN_NAMES)
    if len(pairs) < 128:
        raise ValueError('Too few aligned training pairs')
    relations = RELATIONS if diverse_relations else RELATIONS[:1]
    cases = [{'name': name, 'value': value, 'kind': kind,
              'fact': fact.format(name=name, value=value), 'question': question.format(name=name),
              'allow_retokenization': diverse_relations}
             for kind, values in (('single', train), ('pair', pairs))
             for name in prior.TRAIN_NAMES for value in values for fact, question in relations]
    train_ids = [tokenizer.encode(value, add_special_tokens=False)[0] for value in train]
    eos = tokenizer.eos_token_id
    if eos in train_ids:
        raise ValueError('EOS cannot be a training value')
    paths = {i: PAIR / f'layer-{i}.pt' for i in (6, 12)}
    hashes = {str(i): base.sha(path) for i, path in paths.items()}
    if (adaptive_data['layer_sha256'] != hashes or adaptive_data['writer_sha256'] != original_writer_sha
            or (writer_candidate is not None and any(sources.get(f'layer{i}') != hashes[str(i)] for i in (6, 12)))):
        raise ValueError('Prior head binding mismatch')
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index, path in paths.items():
        model.model.layers[index] = _load_candidate(path, index, model).eval()
    if any(param.is_meta for param in model.parameters()):
        raise ValueError('Unmaterialized parameter')
    writer = TextSemanticWriter(model.config.hidden_size).to('cuda').eval()
    writer.load_state_dict(writer_data['state'], strict=True)
    writer.requires_grad_(joint_writer)
    classes = train_ids + [eos]
    label_index = {token: index for index, token in enumerate(classes)}
    states, slots, masks, labels = prepare(model, tokenizer, writer, writer_data['train_norm'], cases,
                                            label_index, label_index[eos], raw_features=joint_writer)
    if joint_writer:
        with torch.no_grad():
            anchor_slots = norm_vectors(writer(slots), writer_data['train_norm'])
    sampled_ids = sample_output_tokens(model.config.vocab_size, classes, [], 4096, SEED)
    sampled_head = model.lm_head.weight.detach()[sampled_ids].float()
    head = AttentiveSemanticHead(model.lm_head, rank=32, gain=GAIN, max_slots=2,
                                 count_aware=count_aware).to('cuda').train()
    incompatible = head.load_state_dict(adaptive_data['state'], strict=False)
    expected_missing = {f'base.{key}' for key in model.lm_head.state_dict()} | {'query.weight', 'key.weight', 'slot_positions'}
    if count_aware:
        expected_missing.add('count_gate.weight')
    if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise ValueError('Prior adaptive head is incomplete')
    params = [param for name, param in head.named_parameters() if not name.startswith('base.')]
    groups = [{'params': params, 'lr': 2e-3, 'weight_decay': 1e-5}]
    if joint_writer:
        groups.append({'params': list(writer.parameters()), 'lr': 1e-5, 'weight_decay': 0.})
    optimizer = torch.optim.AdamW(groups, foreach=False)
    single_indices = torch.tensor([i for i, case in enumerate(cases) if case['kind'] == 'single'])
    pair_indices = torch.tensor([i for i, case in enumerate(cases) if case['kind'] == 'pair'])
    sampler = torch.Generator(device='cpu').manual_seed(SEED)
    trace = []
    for step in range(STEPS):
        first = single_indices[torch.randint(len(single_indices), (BATCH // 2,), generator=sampler)]
        second = pair_indices[torch.randint(len(pair_indices), (BATCH // 2,), generator=sampler)]
        indexes = torch.cat((first, second)).to('cuda')
        selected_states = states.index_select(0, indexes)
        selected_masks = masks.index_select(0, indexes)
        selected_labels = labels.index_select(0, indexes)
        selected_slots = slots.index_select(0, indexes)
        if joint_writer:
            selected_slots = norm_vectors(writer(selected_slots), writer_data['train_norm'])
        adjusted = head.adjusted_sequence(selected_states, selected_slots, selected_masks, detach_slots=not joint_writer)
        if step % 64 == 0:
            with torch.no_grad():
                full = head.base(adjusted.detach().to(head.base.weight.dtype)).float().reshape(-1, model.config.vocab_size)
                extra = hard_negative_ids(full, sampled_ids, [], 8)
                if extra:
                    sampled_ids.extend(extra)
                    sampled_head = torch.cat((sampled_head, head.base.weight.detach()[extra].float()))
        logits = F.linear(adjusted, sampled_head)
        token_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), selected_labels.reshape(-1),
                                    ignore_index=-100)
        gate_loss = gate_supervision_loss(head.control_logits(selected_states, selected_masks),
                                          selected_labels, label_index[eos])
        anchor_loss = (1 - F.cosine_similarity(selected_slots[selected_masks],
                                               anchor_slots.index_select(0, indexes)[selected_masks], dim=-1).mean()
                       if joint_writer else token_loss.new_zeros(()))
        loss = token_loss + gate_supervision * gate_loss + .2 * anchor_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True)
        if joint_writer:
            writer_gradient = torch.nn.utils.clip_grad_norm_(writer.parameters(), 1., error_if_nonfinite=True)
            if writer_gradient.item() == 0:
                raise RuntimeError('Writer received no gradient')
        optimizer.step()
        if step == 0 or (step + 1) % 128 == 0:
            trace.append({'step': step + 1, 'loss': float(loss.detach()), 'token_loss': float(token_loss.detach()),
                          'gate_loss': float(gate_loss.detach()),
                          'gradient_norm': float(gradient), 'classes': len(sampled_ids),
                          'writer_gradient_norm': float(writer_gradient) if joint_writer else None,
                          'anchor_loss': float(anchor_loss.detach())})
            print(json.dumps(trace[-1]), flush=True)
    if (base.sha(base.MODEL / 'model.safetensors') != base.WEIGHT_SHA or base.sha(writer_path) != writer_sha
            or base.sha(original_writer_path) != original_writer_sha
            or base.sha(adaptive_path) != adaptive_sha or any(base.sha(path) != hashes[str(i)] for i, path in paths.items())):
        raise ValueError('Protected input changed')
    output.mkdir()
    if joint_writer:
        trained_writer_path = output / 'writer.pt'
        atomic_save({'format': 'spora-context-consistency-writer-experiment-v1',
                     'source_sha256': {'writer': original_writer_sha, 'base': base.WEIGHT_SHA,
                                       'layer6': hashes['6'], 'layer12': hashes['12']},
                     'train_norm': writer_data['train_norm'],
                     'state': {name: value.detach().cpu() for name, value in writer.state_dict().items()}},
                    trained_writer_path)
        writer_sha = base.sha(trained_writer_path)
    candidate = output / 'attentive-head.pt'
    atomic_save({'format': 'spora-attentive-semantic-head-v1', 'base_sha256': base.WEIGHT_SHA,
                 'writer_sha256': writer_sha, 'adaptive_sha256': adaptive_sha, 'layer_sha256': hashes,
                 'rank': 32, 'gain': GAIN, 'max_slots': 2, 'count_aware': count_aware,
                 'state': {name: tensor.detach().cpu() for name, tensor in head.state_dict().items()
                           if not name.startswith('base.')}}, candidate)
    held_ids = {tokenizer.encode(value, add_special_tokens=False)[0] for value in held}
    result = {'base_sha256': base.WEIGHT_SHA, 'writer_sha256': writer_sha, 'adaptive_sha256': adaptive_sha,
              'layer_sha256': hashes, 'candidate_sha256': base.sha(candidate), 'train_values': train,
              'train_pair_count': len(pairs), 'cases': len(cases), 'trace': trace,
              'count_aware': count_aware, 'gate_supervision': gate_supervision, 'joint_writer': joint_writer,
              'training_relations': [question for _, question in relations],
              'held_ids_used_as_negative': len(set(sampled_ids) & held_ids),
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Teacher-forced synthetic single- and two-token factual values and fixed question templates.',
                              'Diverse relation mode uses oracle-boundary retokenization when necessary.',
                              'Fact spans and memory slots are supplied by the experiment before the question.',
                              'No EOS vector or supplied output index at generation.',
                              'The source writer and earlier head used previously inspected held values during development.',
                              'Sampled negatives are drawn without using the held-value list; overlaps are recorded.',
                              'No autonomous writing, identity routing, persistent individual or full chat.']}
    with (output / 'result.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'cases': len(cases), 'train_pairs': len(pairs),
                      'held_ids_used_as_negative': result['held_ids_used_as_negative']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--count-aware', action='store_true')
    parser.add_argument('--gate-supervision', type=float, default=0.)
    parser.add_argument('--writer-candidate', type=Path)
    parser.add_argument('--joint-writer', action='store_true')
    parser.add_argument('--diverse-relations', action='store_true')
    args = parser.parse_args()
    main(args.output, args.count_aware, args.gate_supervision, args.writer_candidate, args.joint_writer,
         args.diverse_relations)
