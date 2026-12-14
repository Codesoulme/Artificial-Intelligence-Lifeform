"""Measure a gradual third attention replacement on top of SPORA's two recurrent layers."""

import argparse
from contextlib import contextmanager, nullcontext
import json
from math import atanh
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_chat_backbones import FILES
from scripts.audit_spora_fresh_dialogue import digest
from scripts.benchmark_spora_recurrent_dialogue import (
    MODEL, SOURCE, AutoTokenizer, DynamicCache, cached_bytes, encode, extend_positions, frozen_digest,
    load_full_streamed, load_integrated_runtime, recall_prompts, run_dialogue, torch, using,
)
from scripts.train_qwen_counterfactual_reply_20261122 import HELD, evaluate, records
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.research_gated_recurrent_attention import GatedRecurrentAttention
from spora.research_recurrent_decode import load_recurrent_replacements, replace


TARGET = 24
POSITIONS = 2048
STEPS = 8
ARMS = {'two_layers': None, 'closed_gate': 0., 'gate_quarter': .25, 'gate_half': .5, 'three_layers': 1.}


class GenerationSession:
    """Give each unpadded generation its own side state for the third layer."""

    def __init__(self, decoder, gate):
        self.decoder = decoder
        self.gate = gate
        self.base = decoder.base
        self.position_table_max_position = decoder.position_table_max_position

    def generate(self, **inputs):
        with self.gate.session(unmasked_is_unpadded_causal=True):
            return self.decoder.generate(**inputs)


@contextmanager
def third_attention(block, branch, gate, fraction):
    if fraction is None:
        yield None
    elif fraction == 1.:
        with using({TARGET: (block, branch)}, 'recurrent'):
            yield None
    else:
        with torch.no_grad():
            gate.gate.fill_(atanh(fraction))
        with replace(block, gate):
            yield gate


def decode_trace(decoder, ids, gate, *, forced=None):
    device = ids.device
    cache = DynamicCache(config=decoder.base.config)
    session = gate.session(unmasked_is_unpadded_causal=True) if gate is not None else nullcontext()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline_bytes = torch.cuda.memory_allocated(device)
    started = perf_counter()
    scores, tokens = [], []
    with session:
        current = ids
        for step in range(STEPS):
            output = decoder(input_ids=current, past_key_values=cache, use_cache=True, logits_to_keep=1)
            logits = output.logits[0, -1].float()
            scores.append(logits)
            choice = int(logits.argmax())
            tokens.append(choice)
            current = ids.new_tensor([[choice if forced is None else forced[step]]])
            if step == 0:
                ready = perf_counter()
        torch.cuda.synchronize(device)
        finished = perf_counter()
        side = sum(cached_bytes(gate._session['side_cache']).values()) if gate is not None else 0
        resources = {'prompt_ms': 1000 * (ready - started), 'decode_ms': 1000 * (finished - ready) / (STEPS - 1),
                     'initial_bytes': baseline_bytes, 'peak_bytes': torch.cuda.max_memory_allocated(device),
                     'model_cache_bytes': sum(cached_bytes(cache).values()), 'extra_recurrent_bytes': side}
    matrix = torch.stack(scores).cpu()
    if not bool(torch.isfinite(matrix).all()):
        raise ValueError('The controlled forward produced a non-finite score')
    return matrix, tokens, resources


def controlled(decoder, tokenizer, prompts, block, branch, gate):
    results = []
    for label in ('short', 'long', 'extended'):
        example = next(row for row in prompts if row['length'] == label)
        history = [*example['history'], {'role': 'user', 'content': example['question']}]
        ids = torch.tensor([encode(tokenizer, history)], device=decoder.base.device)
        reference, tokens, baseline = decode_trace(decoder, ids, None)
        row = {'case': example['case'], 'length': label, 'input_tokens': ids.shape[-1],
               'baseline_tokens': tokens, 'arms': {'two_layers': baseline}}
        for name, fraction in tuple(ARMS.items())[1:]:
            with third_attention(block, branch, gate, fraction) as session_gate:
                scores, chosen, resources = decode_trace(decoder, ids, session_gate, forced=tokens)
            exact = torch.equal(reference, scores)
            if fraction == 0. and (not exact or resources['extra_recurrent_bytes']):
                raise RuntimeError('A closed third gate changed the reference scores or allocated recurrent state')
            row['arms'][name] = {**resources, 'logits_exact': exact, 'same_top_tokens': sum(
                a == b for a, b in zip(chosen, tokens, strict=True)), 'max_logit_delta': float((reference - scores).abs().max())}
        results.append(row)
        print(f'Controlled comparison for {label} ({ids.shape[-1]} tokens)', flush=True)
    return results


@torch.inference_mode()
def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    started = perf_counter()
    torch.set_num_threads(2)
    gate_source = Path(__file__).parents[1] / 'spora/research_gated_recurrent_attention.py'
    cache_source = Path(__file__).with_name('benchmark_spora_recurrent_dialogue.py')
    paths = (Path(__file__), gate_source, cache_source, SOURCE, args.checkpoint, *(MODEL / name for name in FILES),
             *(directory / name for directory in args.candidates for name in ('attention.pt', 'comparison.json')))
    sources = {path: digest(path) for path in paths}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    source = json.loads(SOURCE.read_text(encoding='utf-8'))
    prompts = recall_prompts(tokenizer, source, extended=True)
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    replacements = load_recurrent_replacements(decoder, args.candidates, sources[args.checkpoint])
    if tuple(replacements) != (19, 22, TARGET):
        raise ValueError('Expected the two established layers followed by the layer 24 candidate')
    block, branch = replacements.pop(TARGET)
    gate = GatedRecurrentAttention(block.self_attn, branch, base.config).eval().requires_grad_(False)
    individual = frozen_digest(runtime.organism, runtime.state)
    memory = records(runtime.organism, HELD)
    torch.cuda.empty_cache()
    base.lm_head.to(base.device)
    arms = {}
    with using(replacements, 'recurrent'):
        trace = controlled(decoder, tokenizer, prompts, block, branch, gate)
        for name, fraction in ARMS.items():
            if fraction == 0.:
                continue
            arm_start = perf_counter()
            with third_attention(block, branch, gate, fraction) as session_gate:
                active = GenerationSession(decoder, session_gate) if session_gate is not None else decoder
                dialogue = run_dialogue(active, tokenizer, prompts, source['open'])
                readback = evaluate(active, tokenizer, runtime.organism, memory)
            arms[name] = {'mix': fraction, 'dialogue': dialogue, 'memory': readback,
                          'seconds': perf_counter() - arm_start}
            print(name, dialogue['recall_passed'], 'open turns', dialogue['open_turns_passed'],
                  'memory', readback['summary']['exact'], flush=True)
    if (frozen_digest(runtime.organism, runtime.state) != individual
            or any(digest(path) != value for path, value in sources.items())):
        raise ValueError('An input file or the reconstructed individual changed during the audit')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    store_json(args.output, {'controlled': trace, 'arms': arms, 'main_layers': list(replacements), 'target': TARGET,
                             'sources': {str(path): sha for path, sha in sources.items()}, 'positions': POSITIONS,
                             'individual_sha256': individual, 'seconds': perf_counter() - started})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('candidates', type=Path, nargs=3)
    main(parser.parse_args())
