"""Frozen, layer-only historical recall. Never send the value readout to generate."""
import argparse
import faulthandler
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil

from scripts import deepseek_spora_full_stream_loader as loader
from scripts import deepseek_spora_runtime_chat as runtime
from scripts.deepseek_named_binding_probe import KEYS, NAMES
from scripts.deepseek_pooled_address import extract
from scripts.history_boundary_audit import classify_text
from scripts.history_row_loader import INPUT_BYTES, STREAM_BYTES, STREAM_LAYERS, load_history_base
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.internal_memory import enable_event_key_index, enable_independent_provenance, observe_sourced
from spora.sleep_memory import history_site
from spora.value_vocabulary import VALUE_WORDS

torch = loader.torch
ROOT = loader.ROOT / 'runs/research'
CHECKPOINT = ROOT / 'deepseek-spora-structural-reply-output-v2/integrated.pt'
SELECTOR = ROOT / 'deepseek-spora-structural-name-address-bridge-v3/selector.pt'
PINS = ('0efc4a94d9aebf198fcb0098c7b9bbaca2f968feab452d1b75f4133303487d83',
        '95cd5c1ead6c9ea966adf255c59bd7e432984de6c05e646967b650bd37ba15da')
LIMIT = 96
# Keep 96 MiB for shared host staging and the BF16/FP16 device pair (3 x 26.25 MiB).
CAP = (3560 - (INPUT_BYTES + STREAM_BYTES) // 1024**2 + 96) * 1024**2
# First prefill consumed another 581 MiB of host commit on the target laptop.
STARTUP = CAP + 640 * 1024**2
ARMS = ('baseline', 'history', 'other', 'off')


def cases():
    for subject, peer, old, alternate, current in [(2, 3, 4, 7, 1), (5, 6, 7, 4, 2)]:
        for mode, marker in [('past', '以前'), ('current', '现在')]:
            question = f'{NAMES[subject]}{marker}喜欢喝什么？'
            for arm in ARMS:
                past = alternate if arm == 'history' else old
                events = [(KEYS[subject], past), (KEYS[peer], 5 if arm == 'other' else 3),
                          (KEYS[subject], current)]
                yield dict(question=question, mode=mode, arm=arm, events=events,
                           expected=past if mode == 'past' else current)


def crossed_cases(*, holdout=False):
    """Hold one time slot fixed and reverse the target order across subjects."""
    left, right = (0, 1) if holdout else (2, 5)
    for subject, peer, targets in [(left, 3, (4, 7)), (right, 6, (7, 4))]:
        for varied in ('past', 'current'):
            for mode, marker in [('past', '以前'), ('current', '现在')]:
                for arm, target in zip(('baseline', 'swap'), targets, strict=True):
                    old, new = (target, 0) if varied == 'past' else (0, target)
                    yield dict(question=f'{NAMES[subject]}{marker}喜欢喝什么？',
                               mode=mode, varied=varied, arm=arm,
                               events=[(KEYS[subject], old), (KEYS[peer], 3), (KEYS[subject], new)],
                               expected=old if mode == 'past' else new)


def prepare(chat, case):
    question = case['question']
    model = chat.organism
    device = next(model.parameters()).device
    features, masks = extract(chat.base, chat.tokenizer, [question], batch_size=1,
                              last_logit_only=True, device=device)
    soft = chat.structural_selector(features.to(device), masks.to(device))
    keys = [int((a[0] @ b.T).argmax()) for a, b in zip(soft, chat.structural_bases)]
    key = case['events'][0][0]
    mode = case['mode']
    if keys != [key, key] or runtime.constrain_temporal_intent(question, 0) != int(mode == 'past'):
        raise ValueError((question, 'routing mismatch', keys))
    return read_case(model, case, soft)


def read_case(model, case, soft):
    question, mode = case['question'], case['mode']
    key = case['events'][0][0]
    if case['arm'] == 'off':
        return {}, [], None
    state = enable_event_key_index(model, fresh_controlled_state(model))
    state = enable_independent_provenance(model, state)
    for t, (entity, value) in enumerate(case['events']):
        state, decision = observe_sourced(model, state, entity, value, 'direct', 1., t)
        if not decision['current_write'] or decision['history_time'] != t:
            raise ValueError((question, 'unexpected write decision', t, decision['action']))
    selection = runtime._select_effective_memory_event(model, state, key, mode)
    event = 0 if mode == 'past' else None
    if event is not None and (selection['status'] != 'experimental_candidate'
                              or selection['event_time'] != event):
        raise ValueError((question, 'event mismatch', selection))
    args, evidence = runtime._prepare_memory_read(model, state, key, mode, event)
    prediction = int(evidence.argmax(-1).item())
    if prediction != case['expected']:
        raise ValueError((question, case['arm'], 'read mismatch', prediction))
    if event is None:
        args['memory_addresses'] = tuple(a[:1] for a in soft)
        expected = list(zip(state.current, soft))
    else:
        k = torch.tensor([key], device=next(model.parameters()).device)
        m = torch.ones_like(k)
        _, bound = model.representation(k, m, torch.zeros_like(k))
        expected = [(history_site(state.pages[0], i)[0], model.memory_address(site, bound, k, m))
                    for i, site in enumerate(model.memories)]
    return args, expected, prediction


def digest(tensor):
    return sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def capture(chat, question, args, expected, *, limit=LIMIT):
    tok = chat.tokenizer
    prompt = tok.apply_chat_template([dict(role='user', content=question)], tokenize=False,
                                     add_generation_prompt=True)
    if '<think>' not in prompt or '</think>' in prompt:
        raise ValueError('Unexpected template')
    inputs = tok(prompt, add_special_tokens=False, return_tensors='pt').to(next(chat.organism.parameters()).device)
    first, sites, checks, signals = [], [], [], []

    def reader(module, call, out):
        hidden, (matrix,), site, address = call
        if not expected or site != len(checks) % 2:
            raise ValueError('Unexpected read')
        bank, target = expected[site]
        if matrix.shape != bank.shape or address.shape != target.shape:
            raise ValueError('Unexpected read shape')
        checks.append((matrix == bank).all() & (address == target).all())
        if not first:
            q = torch.nn.functional.normalize(address.float(), dim=-1)
            read = torch.bmm(matrix.float(), q.unsqueeze(-1))
            delta = out.float() - hidden.float()
            signals.append((read.cpu(), delta.cpu()))
            sites.append(dict(address=digest(address), bank=digest(matrix), read=digest(read),
                              residual=digest(delta), norm=delta.norm().item()))

    def observe(module, call, out):
        if not first:
            first.append(out.logits[0, -1].float().cpu())

    if set(args) - {'memory_state', 'memory_addresses', 'memory_slots', 'current_only', 'use_cache'}:
        raise ValueError('Unexpected decoder argument')
    hooks = [chat.decoder.reader.register_forward_hook(reader), chat.base.register_forward_hook(observe)]
    try:
        ids = chat.decoder.generate(**inputs, **dict(args, use_cache=True), do_sample=False,
                                    temperature=1., top_p=1., max_new_tokens=limit,
                                    pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
    finally:
        for hook in hooks:
            hook.remove()
    tokens = ids[0, inputs.input_ids.size(1):].tolist()
    if (not tokens or not first or len(checks) != len(expected) * len(tokens) or len(sites) != len(expected)
            or (checks and not torch.stack(checks).all()) or not torch.isfinite(first[0]).all()):
        raise ValueError('Incomplete or inconsistent layer trace')
    trace = dict(prompt=digest(inputs.input_ids), sites=sites, steps=len(tokens),
                 tokens=tokens, logits=digest(first[0]))
    return trace, (first[0].double().softmax(-1), signals)


def compare(rows, samples):
    """Compare only within one prompt. Never persist the raw hidden tensors."""
    baselines = {r['question']: r for r in rows if r['arm'] == 'baseline'}
    for row in rows:
        q, arm = row['question'], row['arm']
        ref = baselines[q]
        probs, signals = samples[q, arm]
        base_probs, base_signals = samples[q, 'baseline']
        if row['prompt'] != ref['prompt'] or len(base_signals) != 2:
            raise ValueError('Invalid matched prompt or baseline')
        if len(signals) != (0 if arm == 'off' else 2) or len(signals) != len(row['sites']):
            raise ValueError('Incomplete paired read')
        row['first_tv'] = float((probs - base_probs).abs().sum() / 2)
        row['same_tokens'] = row['tokens'] == ref['tokens']
        for i, (read, residual) in enumerate(signals):
            site = row['sites'][i]
            if site['address'] != ref['sites'][i]['address']:
                raise ValueError('Address changed within one question')
            base_read, base_residual = base_signals[i]
            site['read_l2'] = float((read - base_read).norm())
            site['residual_l2'] = float((residual - base_residual).norm())


def classify(tok, tokens, question):
    if tokens[-1] != tok.eos_token_id:
        return 'truncated'
    text = tok.decode(tokens[:-1], skip_special_tokens=False)
    return classify_text(text, question)


def check_resources(physical, commit, system_free, *, required=STARTUP):
    if min(physical, system_free) < 2 * 1024**3 or commit < required + 1024**3:
        raise RuntimeError('Insufficient host headroom (physical, commit, disk MiB): '
                           + str(tuple(x // 1024**2 for x in (physical, commit, system_free))))


def guard_forward(module, inputs):
    from scripts.p114_real_pilot import sysmem
    check_resources(*sysmem(), shutil.disk_usage(os.environ['SystemRoot']).free, required=0)


def progress(stage):
    mib = 1024**2
    stats = dict(allocated=torch.cuda.memory_allocated() // mib,
                 reserved=torch.cuda.memory_reserved() // mib)
    if os.name == 'nt':
        from scripts.p114_real_pilot import sysmem
        physical, commit = sysmem()
        stats.update(physical_free=physical // mib, commit_free=commit // mib)
    print(stage, 'MiB', stats, flush=True)


def load_frozen():
    if tuple(map(loader.sha, (CHECKPOINT, SELECTOR))) != PINS:
        raise ValueError('Weight mismatch')
    torch.set_num_threads(2)
    free, total = torch.cuda.mem_get_info()
    if os.name == 'nt':
        from scripts.p114_real_pilot import sysmem
        check_resources(*sysmem(), shutil.disk_usage(os.environ['SystemRoot']).free)
    if free < CAP + 256 * 1024**2:
        raise RuntimeError('Insufficient free VRAM')
    torch.cuda.set_per_process_memory_fraction(CAP / total)
    progress('loading base and reader')
    chat = runtime.load_structural_free_chat(checkpoint=CHECKPOINT, base_loader=load_history_base)
    chat.persist_structural_profile = False
    progress('loading selector')
    runtime.attach_structural_selector(chat, SELECTOR)
    if os.name == 'nt':
        chat.base.register_forward_pre_hook(guard_forward)
    for module in (chat.decoder, chat.organism, chat.structural_selector):
        module.eval().requires_grad_(False)
    return chat


def main(argv=None):
    faulthandler.enable()
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--reverse', action='store_true')
    protocol = parser.add_mutually_exclusive_group()
    protocol.add_argument('--crossed', action='store_true')
    protocol.add_argument('--holdout', action='store_true')
    options = parser.parse_args(argv)
    if options.output.exists():
        raise ValueError('Output exists')
    chat = load_frozen()
    rows, blocks = [], {}
    crossed = options.crossed or options.holdout
    plan = list(crossed_cases(holdout=options.holdout) if crossed else cases())
    if options.holdout:
        from scripts.history_boundary_replay import boundary_stats
        boundary, = chat.tokenizer.encode('</think>', add_special_tokens=False)
    if crossed:
        for index in (0, 4, 7):
            if len(chat.tokenizer.encode(VALUE_WORDS[index], add_special_tokens=False)) != 1:
                raise ValueError('Expected single-token targets')
    with torch.inference_mode():
        for case in plan[::(-1 if options.reverse else 1)]:
            progress(f'prepare {len(rows)+1}')
            args, expected, prediction = prepare(chat, case)
            progress(f'generate {len(rows)+1}')
            trace, sample = capture(chat, case['question'], args, expected)
            if options.holdout:
                first = trace['tokens'][0]
                stats = boundary_stats(sample[0], boundary, first)
                trace['boundary'] = dict(**stats, greedy=first,
                                         tied_top=int((sample[0] == sample[0][first]).sum()))
            status = classify(chat.tokenizer, trace['tokens'], case['question'])
            rows.append(dict(**case, **trace, prediction=prediction, status=status))
            group, samples = blocks.setdefault(case.get('varied'), ([], {}))
            group.append(rows[-1])
            samples[case['question'], case['arm']] = sample
            print(len(rows), case['question'], case['arm'], status, trace['steps'], flush=True)
    for group, samples in blocks.values():
        compare(group, samples)
    peak = torch.cuda.max_memory_allocated()
    result = dict(base=loader.WEIGHT_SHA, pins=PINS, layers=chat.decoder.layer_indices,
                  input_rows=True, streamed_mlps=STREAM_LAYERS, reverse=options.reverse,
                  cap=CAP, reserved=torch.cuda.max_memory_reserved(),
                  peak=peak, limit=LIMIT, rows=rows[::-1] if options.reverse else rows)
    if crossed:
        result['protocol'] = 'crossed-holdout-v1' if options.holdout else 'crossed-v1'
    with options.output.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False, indent=2)
    print('peak', peak)


if __name__ == '__main__':
    main()
