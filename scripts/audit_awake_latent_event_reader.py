"""Compare continuous event input with the native decoder reader on paired histories."""

import argparse
import random
import time
from pathlib import Path

from audit_awake_automatic_history_routing_20261121 import prompt_ids, score
from audit_awake_language_layers import load_layer_pair
from audit_awake_temporal_reference import ALIGNED, PACKED, build_history
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from scripts.deepseek_semantic_value_pilot import WORDS
from scripts.deepseek_spora_memory_answer_distill import _memory_args
from spora.research_latent_event_reader import LatentEventReader, event_vectors
from train_awake_fused_state_reader_20261121 import configure_fused_state


SEED = 18291
TRAIN = ((9, '赵玉秋'), (11, '孔旭'))
HELD = ((24, '严心怡'), (39, '余晓东'))
UNSEEN_VALUES = {3, 7}
ORDINALS = ('一', '二', '三', '四', '五')
ORDINARY = ('请用一句话解释水为什么会结冰。', '你好，今天想听一句鼓励的话。',
            '七加八等于多少？', '把“明早七点集合”改得礼貌一点。')


def questions(name, *, held=False):
    if held:
        yield -1, f'{name}临到现在还保留的是哪一款饮品？'
        for i, n in enumerate(ORDINALS):
            yield i, f'从早到晚数，第{n}次写下来的那款饮品，{name}填的是什么？'
        yield 3, f'{name}末次更改喜好时，换掉的那一款喝的叫什么？'
    else:
        yield -1, f'目前{name}喜欢喝哪种饮料？'
        yield -1, f'请查{name}现行的饮品选择。'
        for i, n in enumerate(ORDINALS):
            yield i, f'查{name}第{n}笔登记，当时想喝什么？'
            yield i, f'看第{i + 1}份有效资料，{name}选的是哪种喝的？'
        yield 3, f'最后一次调整以前，{name}的饮料是什么？'


def prompt(tokenizer, question):
    user = [dict(role='user', content=question)]
    prefix = tokenizer.apply_chat_template(user, tokenize=False, add_generation_prompt=False)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    ids = prompt_ids(tokenizer, question)
    if ids[:len(prefix_ids)] != prefix_ids:
        raise ValueError('User and assistant boundaries do not align in the tokenizer')
    return ids, len(prefix_ids)


def model_inputs(decoder, tokenizer, ids, offset, continuous=None):
    embedding = decoder.base.get_input_embeddings()
    if continuous is None:
        tokens = torch.tensor([ids], device=embedding.weight.device)
        return {'input_ids': tokens, 'attention_mask': torch.ones_like(tokens)}
    slots = continuous.shape[1]
    tokens = torch.tensor([ids[:offset] + [tokenizer.pad_token_id] * slots + ids[offset:]],
                          device=embedding.weight.device)
    visible = embedding(tokens)
    virtual = torch.cat((visible[:, :offset], continuous.to(visible), visible[:, offset + slots:]), dim=1)
    return {'input_ids': tokens, 'attention_mask': torch.ones_like(tokens), 'inputs_embeds': virtual}


def label_ids(tokenizer, value):
    return tokenizer.encode(WORDS[value], add_special_tokens=False) + [tokenizer.eos_token_id]


def prepare_training(organism, tokenizer):
    rng = random.Random(SEED)
    allowed = sorted(set(range(len(WORDS))) - UNSEEN_VALUES)
    rows = []
    seen_values = set()
    for layout in (ALIGNED, PACKED, PACKED, ALIGNED):
        assignments = {key: rng.sample(allowed, 5) for key, _ in TRAIN}
        state, events = build_history(organism, layout, assignments)
        for key, name in TRAIN:
            for version, question in questions(name):
                event = None if version == -1 else events[key][version]
                value = assignments[key][version]
                seen_values.add(value)
                ids, offset = prompt(tokenizer, question)
                rows.append((ids, offset, label_ids(tokenizer, value), event_vectors(organism, state, key, event)))
    if seen_values != set(allowed):
        raise ValueError('Training value split changed')
    return rows


def train(decoder, tokenizer, bridge, rows, steps):
    rng = random.Random(SEED)
    order = list(range(len(rows)))
    optimizer = torch.optim.AdamW(bridge.parameters(), lr=.002, weight_decay=.01)
    history = []
    for step in range(steps):
        index = step % len(rows)
        if index == 0:
            rng.shuffle(order)
        ids, offset, targets, evidence = rows[order[index]]
        inputs = model_inputs(decoder, tokenizer, ids + targets[:-1], offset, bridge(evidence.unsqueeze(0)))
        inputs.pop('input_ids')
        logits = decoder(**inputs, logits_to_keep=len(targets), use_cache=False).logits[0].float()
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor(targets, device=logits.device))
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite bridge loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        history.append(float(loss.detach()))
        if (step + 1) % 32 == 0 or step + 1 == steps:
            window = history[-32:]
            print(f'Step {step + 1}/{steps} mean loss {sum(window) / len(window):.3f}', flush=True)
    return history


@torch.inference_mode()
def generate(decoder, tokenizer, question, continuous=None):
    ids, offset = prompt(tokenizer, question)
    inputs = model_inputs(decoder, tokenizer, ids, offset, continuous)
    result = decoder.generate(**inputs, use_cache=True, max_new_tokens=8, do_sample=False,
                              temperature=None, top_p=None, pad_token_id=tokenizer.pad_token_id,
                              eos_token_id=tokenizer.eos_token_id)
    generated = result[0, inputs['input_ids'].shape[1]:].tolist()
    return generated, tokenizer.decode(generated, skip_special_tokens=True).strip()


def summarize(rows):
    return {subset: {condition: {
                'strict': sum(row['conditions'][condition]['strict'] for row in group),
                'contains': sum(row['conditions'][condition]['contains'] for row in group), 'total': len(group)}
            for condition in ('native', 'latent', 'zero_vectors', 'literal')}
            for subset, group in (('all', rows), ('seen', [r for r in rows if not r['held_value']]),
                                  ('unseen', [r for r in rows if r['held_value']]))}


@torch.inference_mode()
def evaluate(decoder, tokenizer, organism, bridge, layout, facts):
    state, events = build_history(organism, layout, facts)
    rows = []
    for key, name in HELD:
        for variant, (version, question) in enumerate(questions(name, held=True)):
            value = facts[key][version]
            event = None if version == -1 else events[key][version]
            memory = _memory_args(organism, state, {'key': key, 'event_time': event,
                                                   'intent': 'current' if event is None else 'past'})
            reference = score(decoder, tokenizer, question, WORDS[value], memory, 8)
            signal = bridge(event_vectors(organism, state, key, event).unsqueeze(0))
            conditions = {}
            for condition, generated in (
                ('native', (reference['tokens'], reference['answer'])),
                ('latent', generate(decoder, tokenizer, question, signal)),
                ('zero_vectors', generate(decoder, tokenizer, question, torch.zeros_like(signal))),
                ('literal', generate(decoder, tokenizer, question + f'档案里写着「{WORDS[value]}」。')),
            ):
                tokens, answer = generated
                conditions[condition] = dict(tokens=tokens, answer=answer, strict=tokens == label_ids(tokenizer, value),
                                             contains=WORDS[value] in answer)
            rows.append(dict(key=key, variant=variant, question=question, event=event, value=WORDS[value],
                             held_value=value in UNSEEN_VALUES, conditions=conditions))
    return rows


@torch.inference_mode()
def ordinary_outputs(decoder, tokenizer):
    return [generate(decoder, tokenizer, question)[0] for question in ORDINARY]


def main(output, reader, steps):
    if output.exists():
        raise FileExistsError(output)
    start = time.perf_counter()
    report = read(reader.parent / 'result.json')
    source_digests = {str(path): sha(path) for path in (SOURCE, MODEL / 'model.safetensors', reader)}
    if source_digests[str(reader)] != report['reader_sha256']:
        raise ValueError('Unexpected native reader checkpoint')
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    configure_fused_state(decoder, originals, report['fraction'])
    decoder.reader.load_state_dict(torch.load(reader, map_location='cpu', weights_only=True)['state'])
    decoder.requires_grad_(False).eval()
    token_weights = decoder.base.get_input_embeddings().weight
    norm = float(token_weights[:4096].float().norm(dim=-1).median())
    torch.manual_seed(SEED)
    bridge = LatentEventReader(len(organism.memories), organism.config.memory_width, token_weights.shape[1],
                               slots=2, token_norm=norm).to(token_weights.device)
    ordinary_before = ordinary_outputs(decoder, tokenizer)
    rows = prepare_training(organism, tokenizer)
    torch.cuda.reset_peak_memory_stats()
    losses = train(decoder, tokenizer, bridge, rows, steps)
    bridge.eval()
    ordinary_after = ordinary_outputs(decoder, tokenizer)
    if ordinary_before != ordinary_after:
        raise ValueError('Ordinary output changed with the reader disabled')
    facts = {HELD[0][0]: [0, 3, 4, 7, 2], HELD[1][0]: [7, 5, 3, 1, 6]}
    swapped = {key: values[2:] + values[:2] for key, values in facts.items()}
    outcomes = {}
    for name, layout, values in (('aligned', ALIGNED, facts), ('packed', PACKED, facts),
                                 ('packed_swapped', PACKED, swapped)):
        checked = evaluate(decoder, tokenizer, organism, bridge, layout, values)
        outcomes[name] = dict(summary=summarize(checked), rows=checked)
        print(name, outcomes[name]['summary'], flush=True)
    aligned = outcomes['packed']['rows']
    changed = outcomes['packed_swapped']['rows']
    pairs = {}
    for condition in ('native', 'latent', 'zero_vectors', 'literal'):
        a, b = [row['conditions'][condition] for row in aligned], [row['conditions'][condition] for row in changed]
        pairs[condition] = dict(both_strict=sum(x['strict'] and y['strict'] for x, y in zip(a, b, strict=True)),
                                changed=sum(x['tokens'] != y['tokens'] for x, y in zip(a, b, strict=True)), total=len(a))
    if pairs['zero_vectors']['changed']:
        raise ValueError('Zero-vector output should be invariant when only stored values change')
    if any(sha(Path(path)) != digest for path, digest in source_digests.items()):
        raise ValueError('A protected source changed')
    output.mkdir(parents=True)
    candidate = output / 'reader.pt'
    torch.save({'config': bridge.config_dict(), 'state': {name: tensor.detach().cpu()
               for name, tensor in bridge.state_dict().items()}}, candidate)
    write(output / 'result.json', dict(sources=source_digests, candidate_sha256=sha(candidate),
          train_rows=len(rows), training_values=sorted(set(range(len(WORDS))) - UNSEEN_VALUES), steps=steps,
          losses=losses, outcomes=outcomes, counterfactual_pairs=pairs, ordinary_exact=len(ordinary_before),
          peak_gpu_bytes=torch.cuda.max_memory_allocated(), seconds=time.perf_counter() - start))
    print('Counterfactual pairs', pairs, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reader', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=192)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('Expected a positive training step count')
    main(args.output, args.reader, args.steps)
